"""Reproducible staged discovery and feature extraction."""
from pathlib import Path
from collections import defaultdict
import importlib.metadata
import pandas as pd
import numpy as np
from .io import *
from .discovery import scan
from .semantic import Offline,Transformer,normalize,drift,bh,lexical_retrieval
from .syntax import syntax_features
CAND_FIELDS=["candidate_id","window","term","target_start","target_end","target_freq","history_freq","target_docs","history_docs","target_units","history_units","target_pm","history_pm","first_observed_year","length","boundary_stop","internal_stop","min_pmi","mean_tscore","c_value","source_count","source_entropy","source_max_share","source_known_frac","persistence","growth_log2","matched_source_growth","matched_sources","history_absent"]
CTX_FIELDS=["candidate_id","window","term","period","year","doc_id","source","genre","url","text","start","end","occ_id"]
ANNUAL_FIELDS=["candidate_id","term","window","period","year","count","corpus_units","per_million"]
RANK_FIELDS=["candidate_id","window","method","rank","entry_id","reference_form","score"]
DRIFT_FIELDS=CTX_FIELDS+["cluster","matching_basis"]
def newdir(out):
    p=Path(out)
    if p.exists() and any(p.iterdir()):raise ValueError(f"Output directory exists: {p}; choose a fresh path.")
    p.mkdir(parents=True,exist_ok=True);return p
def mine(corpus_path,config,out,encoding="utf-8-sig",text_col=None,allow_tokenized=False):
    c=validate_config(jsonread(config));ds,audit=corpus(corpus_path,encoding,text_col,allow_tokenized);o=newdir(out)
    cc=[];xx=[];aa=[];windows=[]
    for w in c["windows"]:
        cs,ctx,ann,info=scan(ds,w,c);cc+=cs;xx+=ctx;aa+=ann;windows.append(info);print(info,flush=True)
    write(cc,o/"candidates.csv",CAND_FIELDS);write(xx,o/"contexts.csv",CTX_FIELDS);write(aa,o/"annual_frequency.csv",ANNUAL_FIELDS)
    dump({"audit":audit,"config":c,"config_sha256":sha(config),"windows":windows,"candidates_sha256":sha(o/"candidates.csv"),"contexts_sha256":sha(o/"contexts.csv")},o/"manifest.json")
    return o
def enrich(mine_dir,reference,out,encoder_name="offline",syntax_model=None,allow_undated=False,parseme_model=None,retrospective_all=False):
    m=Path(mine_dir);manifest=jsonread(m/"manifest.json");c=manifest["config"];o=newdir(out)
    if sha(m/"candidates.csv")!=manifest["candidates_sha256"] or sha(m/"contexts.csv")!=manifest["contexts_sha256"]:raise ValueError("Mine files changed after manifest")
    candidates=pd.read_csv(m/"candidates.csv").to_dict("records")
    if not candidates:raise ValueError("No candidates; inspect corpus/thresholds")
    ctx=read(m/"contexts.csv").to_dict("records");by=defaultdict(list)
    for r in ctx:
        r["start"],r["end"],r["year"]=int(r["start"]),int(r["end"]),int(r["year"])
        if not (0<=r["start"]<r["end"]<=len(r["text"])) or norm(r["text"][r["start"]:r["end"]])!=r["term"]:raise ValueError("Invalid provenance or offsets")
        by[r["candidate_id"]].append(r)
    enc=Offline() if encoder_name=="offline" else Transformer(c["model_id"],c.get("revision"),c["batch_size"],c["max_length"])
    nlp=None
    if syntax_model:
        import spacy
        nlp=spacy.load(syntax_model,disable=["ner"])
        if "parser" not in nlp.pipe_names:raise ValueError("Dependency parser required")
    es=entries(reference);outrows=[];retrieval=[];cluster=[]
    for w in c["windows"]:
        rs=[dict(r) for r in candidates if r["window"]==w["id"]]
        if not rs:continue
        means={}
        for i in range(0,len(rs),16):
            batch=rs[i:i+16];samples=[r for v in batch for r in by[v["candidate_id"]]]
            x=enc.encode([r["text"] for r in samples],[(r["start"],r["end"]) for r in samples]);idx=0
            for r in batch:
                local=by[r["candidate_id"]];z=x[idx:idx+len(local)];idx+=len(local);t=[j for j,xr in enumerate(local) if xr["period"]=="target"]
                if not t:raise ValueError("No target sample")
                means[r["candidate_id"]]=normalize(z[t].mean(axis=0)[None])[0]
                d,ex=drift(local,z,c["min_semantic_docs"],c["clusters"],c["permutations"],c["seed"]);r.update(d);cluster+=ex
                r.update(syntax_features([local[j] for j in t],nlp))
                if i%160==0 and r is batch[0]:print(w["id"],i,"/",len(rs),flush=True)
        scores=[r for r in rs if pd.notna(r["shift_p"])]
        for r,q in zip(scores,bh([r["shift_p"] for r in scores]) if scores else []):r["shift_q"]=float(q)
        for r in rs:r.setdefault("shift_q",np.nan)
        allowed=es if retrospective_all else eligible_reference(es,w["start"],allow_undated)
        feats,ranks=lexical_retrieval(rs,means,allowed,enc,c["retrieval_k"],shortlist=c.get("reference_shortlist",50));retrieval+=ranks
        for r in rs:r.update(feats[r["candidate_id"]]);outrows.append(r)
        print(w["id"],"eligible external reference",len(allowed),flush=True)
    if parseme_model:
        from .mwe_prior import score_contexts
        score_contexts(m/"contexts.csv",parseme_model,o/"parseme_scores.csv")
        prior=pd.read_csv(o/"parseme_scores.csv").set_index("candidate_id").to_dict("index")
    else:prior={}
    for r in outrows:
        r.update(prior.get(r["candidate_id"],{"parseme_mwe_score":np.nan,"parseme_context_n":np.nan}))
    write(outrows,o/"features.csv")
    # Transparent triage, available BEFORE annotation; ranks are priorities, not labels.
    screen=pd.DataFrame(outrows)
    for _,g in screen.groupby("window"):
        ix=g.index
        def pct(k,ascending=True):
            return g[k].rank(pct=True,ascending=ascending).fillna(0.5)
        unknown=(1-g.exact_reference).fillna(.5)
        form=(pct("growth_log2")+pct("c_value")+pct("target_docs")+unknown+g.history_absent)/5
        variant=(pct("growth_log2")+pct("char_best")+pct("knowledge_best")+unknown)/4
        sense=(pct("apd")+pct("js_divergence")+pct("growth_log2")+(1-g.history_absent))/4
        sense=sense.where(g.sem_available==1,np.nan)
        screen.loc[ix,"form_priority"]=form;screen.loc[ix,"variant_priority"]=variant;screen.loc[ix,"sense_priority"]=sense
    screen["review_priority"]=screen[["form_priority","variant_priority","sense_priority"]].max(axis=1)
    screen["status"]="candidate_for_human_review"
    screen.sort_values(["window","review_priority"],ascending=[True,False])[["candidate_id","window","term","target_freq","target_docs","first_observed_year","form_priority","variant_priority","sense_priority","review_priority","status"]].to_csv(o/"screening.csv",index=False,encoding="utf-8-sig")
    write(retrieval,o/"reference_ranks.csv",RANK_FIELDS);write(cluster,o/"cluster_examples.csv",DRIFT_FIELDS)
    versions={}
    for v in ("numpy","pandas","scikit-learn","scipy","spacy","torch","transformers","rdflib"):
        try:versions[v]=importlib.metadata.version(v)
        except importlib.metadata.PackageNotFoundError:pass
    dump({"mine_manifest":manifest,"reference_sha256":sha(reference) if reference else None,"reference_count":len(es),"reference_retrieval_policy":"full character search; neural reranking of top lexical shortlist","reference_shortlist":c.get("reference_shortlist",50),"allow_undated_reference":allow_undated,"reference_policy":"ALL snapshots (including later/undated): retrospective only" if retrospective_all else ("undated enabled: retrospective external-resource setting" if allow_undated else "strictly predating target window; undated excluded"),"parseme_model_sha256":sha(parseme_model) if parseme_model else None,"parseme_policy":"retrospective auxiliary features" if parseme_model else "not used as model feature","encoder":encoder_name,"model_id":c["model_id"] if encoder_name=="transformer" else None,"model_revision":getattr(enc,"revision",None),"syntax_model":syntax_model,"syntax_meta":nlp.meta.get("version") if nlp else None,"versions":versions,"features_sha256":sha(o/"features.csv")},o/"manifest.json")
    return o
def annotation_queue(feature_dir,out,n_per_stratum=40,seed=42):
    f=pd.read_csv(Path(feature_dir)/"features.csv");rng=np.random.default_rng(seed)
    f["reference_stratum"]=f.exact_reference.fillna(-1).astype(int).astype(str)
    f["history_stratum"]=f.history_absent.astype(int).astype(str)
    f["freq_stratum"]=f.groupby("window")["target_docs"].transform(lambda x:(x>=x.median()).astype(int)).astype(str)
    samples=[]
    for key,g in f.groupby(["window","reference_stratum","history_stratum","freq_stratum"],sort=True):
        n=min(n_per_stratum,len(g))
        for ix in rng.choice(g.index,n,replace=False):
            r=g.loc[ix];samples.append({"candidate_id":r.candidate_id,"window":r.window,"term":r.term,"family_id":"","label":"","canonical_id":"","first_evidence_year":"","prior_evidence":"","evidence":"","meaning":"","adjudication_note":"","sampling_stratum":"|".join(key),"inclusion_probability":n/len(g)})
    rng.shuffle(samples);write(samples,out,GOLD_FIELDS+["sampling_stratum","inclusion_probability"])
    return samples
