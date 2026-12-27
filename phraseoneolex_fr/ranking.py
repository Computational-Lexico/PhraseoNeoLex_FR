"""Supervised candidate-window ranking. Explicit chronological, family-disjoint evaluation."""
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score,precision_recall_fscore_support,classification_report,f1_score,roc_auc_score,cohen_kappa_score
import joblib
from .io import *
from .pipeline import newdir
GROUPS={
 "form":["length","boundary_stop","internal_stop","reference_available","exact_reference","char_best","char_margin"],
 "phraseology":["min_pmi","mean_tscore","c_value","syntax_available","dependency_connected","internal_dep_ratio","pos_pattern_consistency","nominal_pattern_ratio","verbal_pattern_ratio","lemma_variation_ratio"],
 "temporal":["target_freq","target_docs","history_freq","history_docs","target_pm","history_pm","history_absent","growth_log2","matched_source_growth","matched_sources","source_count","source_entropy","source_max_share","source_known_frac","persistence"],
 "semantic":["sem_history_n","sem_target_n","sem_available","matched_sem_n","matched_source_genre","matched_genre","unmatched_semantic","target_dispersion","historical_dispersion","apd","centroid_distance","excess_apd","js_divergence","shift_p","shift_q","semantic_form_best","semantic_form_margin"],
 "mwe_prior":["parseme_mwe_score","parseme_context_n"],
 "knowledge":["knowledge_best","knowledge_margin","knowledge_pivot_overlap","knowledge_metadata_available"]
}
SYNTAX=["syntax_available","dependency_connected","internal_dep_ratio","pos_pattern_consistency","nominal_pattern_ratio","verbal_pattern_ratio","lemma_variation_ratio"]
ALL=[c for g in GROUPS.values() for c in g]
def gold_frame(features,gold):
    g=read(gold);require(g,GOLD_FIELDS)
    if g.candidate_id.duplicated().any():raise ValueError("Gold candidate_id duplicates; adjudicate")
    if not set(g.label)<=set(LABELS)|{""}:raise ValueError("Invalid label")
    g=g[g.label.isin(set(LABELS)-{"uncertain"})].copy()
    if g.empty:raise ValueError("No adjudicated labels")
    if (g.family_id.str.strip()=="").any():raise ValueError("Every adjudicated record requires family_id")
    f=pd.read_csv(features);require(f,["candidate_id","window","term"]+ALL)
    if f.candidate_id.duplicated().any():raise ValueError("Duplicate features")
    d=g.merge(f,on=["candidate_id","window","term"],how="left",validate="one_to_one",indicator=True)
    if (d._merge!="both").any():raise ValueError("Gold candidates missing/mismatched; maintain frozen pool IDs")
    d=d.drop(columns="_merge")
    d["y"]=d.label.isin(POSITIVE).astype(int)
    # Gold evidence must be investigated independently, not assumed by the code.
    for r in d.itertuples():
        if r.y and (not r.evidence.strip() or not r.prior_evidence.strip() or not r.first_evidence_year.strip()):raise ValueError(f"Positive {r.candidate_id} lacks attestation and prior search fields")
        if r.y:
            y=year(r.first_evidence_year)
            if y is None or not r.target_start<=y<=r.target_end:raise ValueError(f"Positive {r.candidate_id}: evidence date outside target window")
        if r.label=="new_variant" and not r.canonical_id.strip():raise ValueError("New variant requires canonical ID; manually adjudicate")
        if r.label=="new_sense" and not r.meaning.strip():raise ValueError("New sense needs interpretation")
    return d
def strict_split(d):
    # Union family, normalized surface and gold original canonical IDs across windows.
    n=len(d);par=list(range(n));seen={}
    def root(i):
        while par[i]!=i:par[i]=par[par[i]];i=par[i]
        return i
    for i,r in enumerate(d.itertuples()):
        keys=[("family",r.family_id),("surface",norm(r.term))]
        if r.canonical_id:keys.append(("canonical",r.canonical_id))
        for k in keys:
            if k in seen:par[root(i)]=root(seen[k])
            else:seen[k]=i
    d=d.copy();d["component"]=[root(i) for i in range(n)]
    order={"train":0,"dev":1,"test":2}
    if not set(d.window)<=set(order):raise ValueError("Unknown window")
    d["order"]=d.window.map(order);latest=d.groupby("component").order.transform("max")
    removed=d[d.order!=latest][["candidate_id","window","term","family_id","component"]]
    kept=d[d.order==latest].copy()
    split={k:kept[kept.window==k].copy().reset_index(drop=True) for k in order}
    for k,v in split.items():
        if v.y.nunique()!=2:raise ValueError(f"{k} needs both positive and negative families after chronological family holdout.")
    parts=list(split.values())
    for i in range(len(parts)):
        for j in range(i):
            assert not set(parts[i].component)&set(parts[j].component)
    return split,removed
def columns(groups):return [v for k in groups for v in GROUPS[k]]
def feature_matrix(df,cols):
    x=df[cols].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan).to_numpy(float)
    # Count/rate/association measures may be heavy-tailed; use fixed signed log on selected count features.
    for i,c in enumerate(cols):
        if c in {"target_freq","target_docs","history_freq","history_docs","target_pm","history_pm","c_value","source_count","matched_sources","sem_history_n","sem_target_n","matched_sem_n"}:x[:,i]=np.sign(x[:,i])*np.log1p(np.abs(x[:,i]))
    return x
def preprocess():
    # Keep missing indicator explicit, imputers learned only on training split.
    return make_pipeline(SimpleImputer(strategy="constant",fill_value=0.,add_indicator=True,keep_empty_features=True),StandardScaler())
class PairRanker:
    """Pairwise logistic ranking with matched hard-negative sampling."""
    def __init__(self,C=1.,seed=42,hard=True):self.C=C;self.seed=seed;self.hard=hard
    def fit(self,X,d):
        self.pre=preprocess().fit(X);z=self.pre.transform(X);rng=np.random.default_rng(self.seed)
        differences=[];weights=[];counts=Counter()
        for window,g in d.groupby("window"):
            positives=g.index[g.y==1].to_numpy();neg=g.index[g.y==0].to_numpy()
            for a in positives:
                if not len(neg):continue
                random=rng.choice(neg,min(8,len(neg)),replace=False)
                selected={int(b):1. for b in random}
                if self.hard:
                    # Negative examples with similar frequency and reference status, shared
                    # families and high apparent novelty. Gold labels used only in TRAIN.
                    freqgap=np.abs(np.log1p(d.loc[neg,"target_docs"].to_numpy())-np.log1p(d.loc[a,"target_docs"]))
                    samefamily=(d.loc[neg,"family_id"].to_numpy()==d.loc[a,"family_id"]).astype(float)
                    same_ref=(d.loc[neg,"exact_reference"].fillna(-1).to_numpy()==(d.loc[a,"exact_reference"] if pd.notna(d.loc[a,"exact_reference"]) else -1)).astype(float)
                    priority=3*samefamily+same_ref-freqgap+.15*d.loc[neg,"growth_log2"].fillna(0).to_numpy()
                    difficult=neg[np.argsort(-priority,kind="stable")[:min(8,len(neg))]]
                    for b in difficult:selected[int(b)]=2.
                for b,w in selected.items():
                    delta=z[a]-z[b];differences.extend([delta,-delta]);weights.extend([w,w]);counts["pairs"]+=1;counts["hard_pairs"]+=int(w>1)
        if not differences:raise ValueError("No positive/negative training pairs")
        self.model=LogisticRegression(C=self.C,fit_intercept=False,max_iter=1500,random_state=self.seed).fit(np.asarray(differences),np.tile([1,0],len(differences)//2),sample_weight=weights)
        self.counts=dict(counts);return self
    def score(self,X):return self.model.decision_function(self.pre.transform(X))
def threshold(y,s):
    # Development-only threshold; optimize balanced positive/negative macro-F1.
    vals=np.unique(s);grid=np.r_[vals[0]-1,(vals[1:]+vals[:-1])/2,vals[-1]+1]
    return float(max(grid,key=lambda v:f1_score(y,s>=v,average="macro",zero_division=0)))
def metrics(y,s,p,k=(10,25,50)):
    y=np.asarray(y,dtype=int);s=np.asarray(s);p=np.asarray(p,dtype=int);order=np.argsort(-s,kind="stable");positive=int(y.sum())
    pr,re,f,_=precision_recall_fscore_support(y,p,average="binary",zero_division=0)
    out={"n":len(y),"n_positive":positive,"ap":float(average_precision_score(y,s)),"roc_auc":float(roc_auc_score(y,s)),"precision":float(pr),"recall":float(re),"f1":float(f),"macro_f1":float(f1_score(y,p,average="macro",zero_division=0))}
    for a in k:
        top=y[order[:min(a,len(y))]];out[f"precision_at_{a}"]=float(top.mean());out[f"recall_at_{a}"]=float(top.sum()/positive)
    return out
def paired_bootstrap(d,s1,s2,seed=42,B=500):
    rng=np.random.default_rng(seed);groups=list(d.groupby("component").indices.values());deltas=[]
    if len(groups)<2:return {"n_groups":len(groups),"note":"Too few groups"}
    y=d.y.to_numpy()
    for _ in range(B):
        ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        if len(set(y[ix]))<2:continue
        deltas.append(average_precision_score(y[ix],s2[ix])-average_precision_score(y[ix],s1[ix]))
    return {"n_groups":len(groups),"valid_resamples":len(deltas),"delta_ap":float(average_precision_score(y,s2)-average_precision_score(y,s1)),"ci95":[float(v) for v in np.quantile(deltas,[.025,.975])] if deltas else None}
def run(feature_dir,gold,out,seed=42):
    path=Path(feature_dir);fm=jsonread(path/"manifest.json")
    if sha(path/"features.csv")!=fm["features_sha256"]:raise ValueError("Features modified after manifest.")
    d=gold_frame(path/"features.csv",gold);split,removed=strict_split(d);o=newdir(out);tr,dv,te=[split[k] for k in ("train","dev","test")]
    write(removed,o/"excluded_overlap.csv");dump({k:v.candidate_id.tolist() for k,v in split.items()},o/"split.json")
    print("Gold split", {k:dict(n=len(v),positive=int(v.y.sum())) for k,v in split.items()},"overlaps dropped",len(removed),flush=True)
    summaries=[];reports={};preds={};scores_by={}
    def evaluate(name,sd,st,cols=None,extra=None):
        cut=threshold(dv.y.to_numpy(),sd);pp=(st>=cut).astype(int)
        m=metrics(te.y,st,pp);vd=metrics(dv.y,sd,sd>=cut);r={"model":name,"threshold":cut,"dev_ap":vd["ap"],"dev_macro_f1":vd["macro_f1"],**m};summaries.append(r)
        # Separate recall per innovation subtype against annotated test pool.
        sub={label:{"n":int(sum(te.label==label)),"predicted_positive":int(sum(pp[te.label==label]))} for label in sorted(set(te.label))}
        reports[name]={"development":vd,"test":m,"by_gold_subtype":sub,"features":cols,"parameters":extra or {}}
        pred=te[["candidate_id","window","term","family_id","component","label","y","canonical_id"]].copy();pred["score"]=st;pred["prediction"]=pp;pred["rank"]=pd.Series(-st).rank(method="first").astype(int)
        pred=pred.sort_values("rank");pred.to_csv(o/f"{name}_predictions.csv",index=False,encoding="utf-8-sig");scores_by[name]=st;preds[name]=pp
        print(name,"AP",round(m["ap"],3),flush=True)
    def old(v):return (1-v.exact_reference.fillna(1).to_numpy())*(np.log1p(v.target_freq.to_numpy())+1)
    evaluate("oov_frequency",old(dv),old(te),extra={"note":"Unknown/undated-reference excluded; known forms get score zero"})
    evaluate("frequency_only",np.log1p(dv.target_docs.to_numpy()),np.log1p(te.target_docs.to_numpy()))
    evaluate("growth_only",dv.growth_log2.to_numpy(),te.growth_log2.to_numpy())
    def learner(name,cols,mode="logistic",hard=True):
        xs=[feature_matrix(v,cols) for v in (tr,dv,te)];best=None
        for C in (.1,1.,10.):
            if mode=="pair":
                model=PairRanker(C,seed,hard).fit(xs[0],tr);sd=model.score(xs[1])
            else:
                model=make_pipeline(preprocess(),LogisticRegression(C=C,class_weight="balanced",max_iter=1500,random_state=seed)).fit(xs[0],tr.y)
                sd=model.decision_function(xs[1])
            ap=average_precision_score(dv.y,sd)
            if best is None or ap>best[0]:best=(ap,C,model,sd)
        _,C,model,sd=best;st=model.score(xs[2]) if mode=="pair" else model.decision_function(xs[2]);extra={"C":C}
        if mode=="pair":extra.update(model.counts)
        evaluate(name,sd,st,cols,extra);joblib.dump({"model":model,"columns":cols,"mode":mode},o/f"{name}.joblib")
    learner("logistic_form",columns(["form"]));learner("logistic_form_temporal",columns(["form","temporal"]));learner("logistic_full",ALL)
    learner("pairwise_random",ALL,"pair",False);learner("pairwise_full",ALL,"pair")
    for group in GROUPS:
        learner("pairwise_without_"+group,[v for v in ALL if v not in GROUPS[group]],"pair")
    learner("pairwise_without_syntax",[v for v in ALL if v not in SYNTAX],"pair")
    # subtype classification only among truly innovative gold rows; not end-to-end.
    tp=tr[tr.y==1];vp=dv[dv.y==1];ep=te[te.y==1];subreport={"status":"insufficient subtype diversity"};subtype_model=None
    if tp.label.nunique()>=2 and len(ep):
        best=None
        for C in (.1,1.,10.):
            model=make_pipeline(preprocess(),LogisticRegression(C=C,max_iter=1500,class_weight="balanced",random_state=seed)).fit(feature_matrix(tp,ALL),tp.label)
            score=f1_score(vp.label,model.predict(feature_matrix(vp,ALL)),average="macro",zero_division=0)
            if best is None or score>best[0]:best=(score,C,model)
        subtype_model=best[2];p=subtype_model.predict(feature_matrix(ep,ALL))
        subreport={"status":"conditional on gold positive","n":len(ep),"C":best[1],"report":classification_report(ep.label,p,labels=sorted(POSITIVE),zero_division=0,output_dict=True)}
        write([{"candidate_id":cid,"gold":g,"prediction":v} for cid,g,v in zip(ep.candidate_id,ep.label,p)],o/"subtype_predictions.csv")
        joblib.dump({"model":subtype_model,"columns":ALL},o/"subtype_model.joblib")
        endpred=subtype_model.predict(feature_matrix(te,ALL))
        endpred=np.where(preds["pairwise_full"]==1,endpred,"not_neologism")
        endgold=np.where(te.y==1,te.label,"not_neologism")
        subreport["end_to_end_on_annotated_pool"]=classification_report(endgold,endpred,labels=sorted(POSITIVE|{"not_neologism"}),zero_division=0,output_dict=True)
    write(summaries,o/"summary.csv");dump(reports,o/"metrics.json");dump(subreport,o/"subtype_metrics.json")
    # Operational ranked list over all held-out chronological candidates, including
    # unannotated and potentially seen families; never report it as strict evaluation.
    f=pd.read_csv(path/"features.csv");pool=f[f.window=="test"].copy()
    artifact=joblib.load(o/"pairwise_full.joblib");score=artifact["model"].score(feature_matrix(pool,artifact["columns"]))
    cut=next(r["threshold"] for r in summaries if r["model"]=="pairwise_full")
    pool["ranking_score"]=score;pool["above_dev_threshold"]=(score>=cut).astype(int);pool["status"]="candidate_for_human_review"
    suggest=subtype_model.predict(feature_matrix(pool,ALL)) if subtype_model is not None else np.repeat("positive_unspecified",len(pool))
    pool["suggested_innovation_type"]=np.where(score>=cut,suggest,"below_review_threshold")
    pool=pool.sort_values("ranking_score",ascending=False);pool["rank"]=np.arange(1,len(pool)+1)
    pool[["rank","candidate_id","window","term","ranking_score","above_dev_threshold","suggested_innovation_type","target_freq","history_freq","first_observed_year","status"]].to_csv(o/"ranked_test_candidates.csv",index=False,encoding="utf-8-sig")
    ranks=pd.read_csv(path/"reference_ranks.csv");vg=te[(te.label=="new_variant") & (te.canonical_id!="")]
    retrieval={}
    for method in ("char","form_context","knowledge_context"):
        rank=ranks[ranks.method==method];rec=[]
        for r in vg.itertuples():
            found=rank[(rank.candidate_id==r.candidate_id)&(rank.entry_id==r.canonical_id)]
            rec.append(int(found.iloc[0]["rank"]) if len(found) else 0)
        retrieval[method]={"n_gold_variants":len(rec),"mrr_truncated":float(np.mean([1/v if v else 0 for v in rec])) if rec else None,"recall_at_5":float(np.mean([0<v<=5 for v in rec])) if rec else None,"retrieved_at_any_rank":sum(v>0 for v in rec)}
    dump(retrieval,o/"variant_retrieval.json")
    dump({name:paired_bootstrap(te,scores_by[name],scores_by["pairwise_full"],seed) for name in ("logistic_form","logistic_full","pairwise_random","pairwise_without_semantic","pairwise_without_knowledge","pairwise_without_temporal","pairwise_without_syntax")},o/"paired_bootstrap.json")
    dump({"feature_manifest":fm,"gold_sha256":sha(gold),"feature_sha256":sha(path/"features.csv"),"split_sha256":sha(o/"split.json"),"seed":seed,"denominator":"adjudicated candidate pool, not corpus-wide recall","test_use":"predeclared models; all threshold/C selection on dev only","split_counts":{k:len(v) for k,v in split.items()},"overlap_excluded":len(removed)},o/"manifest.json")
    return summaries
def coverage(features,independent_gold):
    f=pd.read_csv(features);g=read(independent_gold);require(g,["window","term"])
    keys=set(zip(f.window,f.term.map(norm)));gold=set(zip(g.window,g.term.map(norm)))
    if not gold:raise ValueError("Independent gold list is empty")
    matched=gold&keys
    return {"independent_positive_types":len(gold),"discovered":len(matched),"candidate_recall":len(matched)/len(gold),"missed":[{"window":w,"term":t} for w,t in sorted(gold-matched)]}
def agreement(a,b):
    x=read(a);y=read(b)
    if x.candidate_id.duplicated().any() or y.candidate_id.duplicated().any():raise ValueError("Duplicate annotation IDs")
    j=x[["candidate_id","label"]].merge(y[["candidate_id","label"]],on="candidate_id");j=j[(j.label_x!="")&(j.label_y!="")]
    if not len(j):raise ValueError("No paired annotations")
    kap=cohen_kappa_score(j.label_x,j.label_y);return {"n":len(j),"agreement":float((j.label_x==j.label_y).mean()),"cohen_kappa":float(kap) if np.isfinite(kap) else None}
