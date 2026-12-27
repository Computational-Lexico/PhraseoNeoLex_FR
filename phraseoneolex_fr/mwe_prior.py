"""PARSEME 2.0 French auxiliary MWE identification, NOT neology gold.
Contiguous 2–6 surface-word spans, sampled negatives, official split.
"""
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np,pandas as pd,joblib,re
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score,precision_recall_fscore_support,classification_report
from .io import norm,sha,write,dump
from .discovery import TOKEN,STOP
def cupt_sentences(path):
    header=None;rows=[]
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines()+[""]:
        if line.startswith("# global.columns"):
            header=line.split("=",1)[-1].split()
            if "PARSEME:MWE" not in header:raise ValueError("Missing PARSEME:MWE column")
        elif line.startswith("#"):continue
        elif not line.strip():
            if rows:yield rows;rows=[]
        else:
            fields=line.split("\t")
            if header is None:raise ValueError("CUPT global.columns header missing")
            if len(fields)!=len(header):raise ValueError(f"Malformed CUPT row in {path}")
            r=dict(zip(header,fields))
            if r["ID"].isdigit():rows.append(r)
            # Ignore UD multiword container rows and empty nodes.
def feat(ws,a,b):
    term=ws[a:b];left=ws[a-1] if a else "<BOS>";right=ws[b] if b<len(ws) else "<EOS>"
    d={"length":len(term),"boundary_stop":int(term[0] in STOP or term[-1] in STOP),"n_stop":sum(t in STOP for t in term),"left="+left:1,"right="+right:1}
    for i,w in enumerate(term):
        for v in ("word="+w,"position="+str(i)+":"+w,"prefix="+w[:3],"suffix="+w[-3:]):d[v]=1
    for x,y in zip(term,term[1:]):d["pair="+x+" "+y]=1
    return d

def samples(path,seed=42,negative_cap=12):
    rng=np.random.default_rng(seed);stats=Counter()
    for rows in cupt_sentences(path):
        stats["sentences"]+=1
        # '_' means unspecified annotation; avoid calling such tokens negatives.
        if any(r["PARSEME:MWE"]=="_" for r in rows):
            stats["unannotated_sentences_excluded"]+=1;continue
        ws=[];pos={};groups=defaultdict(set);cat={}
        for i,r in enumerate(rows):
            words=[norm(m.group()) for m in TOKEN.finditer(r["FORM"])]
            pos[i]=list(range(len(ws),len(ws)+len(words)));ws+=words
            ann=r["PARSEME:MWE"]
            if ann in ("*",""):continue
            for q in ann.split(";"):
                key,_,typ=q.partition(":")
                if not key.isdigit():raise ValueError(f"Unexpected MWE annotation: {q}")
                groups[key].add(i)
                if typ:cat[key]=typ
        positives={};blocked=set()
        for key,ix in groups.items():
            token_ix=sorted(ix);j=sorted({v for i in token_ix for v in pos[i]})
            stats["annotated_occurrences"]+=1
            if len(j)<2 or len(j)>6 or j!=list(range(j[0],j[-1]+1)) or token_ix!=list(range(token_ix[0],token_ix[-1]+1)):
                stats["unsupported_occurrences"]+=1;blocked.update(j);continue
            positives[(j[0],j[-1]+1)]=cat.get(key,"unknown")
        negatives=[(a,b) for a in range(len(ws)) for b in range(a+2,min(len(ws),a+6)+1) if (a,b) not in positives and not blocked.intersection(range(a,b))]
        if len(negatives)>negative_cap:negatives=[negatives[i] for i in rng.choice(len(negatives),negative_cap,replace=False)]
        for (a,b),c in positives.items():
            stats["positive_spans"]+=1
            yield feat(ws,a,b),1," ".join(ws[a:b]),c,stats
        for a,b in negatives:
            stats["sampled_negative_spans"]+=1
            yield feat(ws,a,b),0," ".join(ws[a:b]),"not_annotated_exact_span",stats

def fit_parseme(root,out,seed=42):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for k in ("train","dev","test"):
        if not (root/f"{k}.cupt").is_file():raise FileNotFoundError(root/f"{k}.cupt")
    h=FeatureHasher(n_features=2**18,input_type="dict",alternate_sign=False)
    m=SGDClassifier(loss="log_loss",alpha=1e-5,random_state=seed,average=True)
    train_forms=set();X=[];Y=[];stats={}
    def flush():
        if X:m.partial_fit(h.transform(X),Y,classes=[0,1]);X.clear();Y.clear()
    train_counts=Counter()
    for x,y,t,c,s in samples(root/"train.cupt",seed):
        X.append(x);Y.append(y);train_counts=dict(s)
        if y:train_forms.add(t)
        if len(X)>=2048:flush()
    flush()
    if not train_counts.get("positive_spans") or not train_counts.get("sampled_negative_spans"):raise ValueError("No training classes in PARSEME")
    stats["train"]=train_counts
    def eval_split(split):
        data=list(samples(root/f"{split}.cupt",seed))
        if not data:raise ValueError(f"No sampled spans in {split}")
        stats[split]=dict(data[-1][-1])
        y=np.array([v[1] for v in data]);scores=m.predict_proba(h.transform(v[0] for v in data))[:,1]
        forms=[v[2] for v in data];cats=[v[3] for v in data]
        if len(set(y))!=2:raise ValueError(f"Both classes required: {split}")
        return y,scores,forms,cats
    yd,sd,_,_=eval_split("dev")
    def f1(y,s,t):return precision_recall_fscore_support(y,s>=t,average="binary",zero_division=0)[2]
    th=float(max(np.linspace(.05,.95,19),key=lambda t:f1(yd,sd,t)))
    yt,st,forms,cats=eval_split("test")
    def metrics(y,s):
        p,r,f,_=precision_recall_fscore_support(y,s>=th,average="binary",zero_division=0)
        return dict(n=len(y),n_positive=int(sum(y)),ap=float(average_precision_score(y,s)),precision=float(p),recall=float(r),f1=float(f))
    unseen=np.array([v not in train_forms for v in forms])
    report={"task":"MWE identification on sampled exact contiguous spans; NOT full CUPT F1 or neology classification","threshold_dev":th,"counts":stats,"dev":metrics(yd,sd),"test":metrics(yt,st),"test_unseen_form":metrics(yt[unseen],st[unseen]) if len(set(yt[unseen]))==2 else None,"files":{k:sha(root/f"{k}.cupt") for k in ("train","dev","test")},"release_policy":"2026 auxiliary retrospective source; no historical attestation"}
    dump(report,out/"parseme_metrics.json");joblib.dump({"model":m,"hasher":h,"threshold":th},out/"mwe_prior.joblib")
    write([{"form":t,"gold_mwe":int(y),"score":float(s),"category":c,"seen_positive_train":int(not u)} for t,y,s,c,u in zip(forms,yt,st,cats,unseen)],out/"parseme_test_spans.csv")
    return report

def score_contexts(context_csv,model_path,out):
    d=pd.read_csv(context_csv,keep_default_na=False)
    a=joblib.load(model_path);examples=[];ids=[]
    for r in d[d.period=="target"].itertuples():
        ms=list(TOKEN.finditer(r.text))
        idx=[i for i,t in enumerate(ms) if t.start()>=int(r.start) and t.end()<=int(r.end)]
        if not idx or len(idx)<2 or len(idx)>6:continue
        ws=[norm(t.group()) for t in ms]
        if norm(" ".join(ws[idx[0]:idx[-1]+1]))!=r.term:continue
        examples.append(feat(ws,idx[0],idx[-1]+1));ids.append(r.candidate_id)
    if not examples:
        write([],out,["candidate_id","parseme_mwe_score","parseme_context_n"]);return
    s=a["model"].predict_proba(a["hasher"].transform(examples))[:,1]
    result=pd.DataFrame({"candidate_id":ids,"p":s}).groupby("candidate_id").p.agg(parseme_mwe_score="mean",parseme_context_n="size").reset_index()
    write(result,out)
