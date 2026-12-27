"""Blind annotation packets and explicit human adjudication checkpoints."""
from pathlib import Path
import numpy as np,pandas as pd
from .io import *
from .pipeline import annotation_queue
from .ranking import gold_frame,strict_split,agreement
from .discovery import sentences

def prepare_packets(feature_dir,mine_dir,corpus_path,ref_review,out,n=40,passages_per_window=30,seed=42):
    f,m,o=map(Path,(feature_dir,mine_dir,out));o.mkdir(parents=True,exist_ok=True)
    if any(o.iterdir()):raise ValueError("Annotation directory already exists; preserve annotation work")
    fm=jsonread(f/"manifest.json");mm=jsonread(m/"manifest.json")
    if fm["mine_manifest"]["candidates_sha256"]!=mm["candidates_sha256"] or sha(f/"features.csv")!=fm["features_sha256"] or sha(m/"contexts.csv")!=mm["contexts_sha256"]:
        raise ValueError("Mismatched or modified runs")
    if sha(corpus_path)!=mm["audit"]["corpus_sha256"]:raise ValueError("Corpus changed")
    q=o/"queue.csv";annotation_queue(f,q,n,seed);d=read(q)
    # Keep design information separate so annotators see no scores/strata.
    blank=d[GOLD_FIELDS].copy()
    for name in ("annotator_A.csv","annotator_B.csv","adjudication.csv"):
        write(blank,o/name,GOLD_FIELDS)
    ctx=read(m/"contexts.csv");ctx=ctx[ctx.candidate_id.isin(d.candidate_id)]
    write(ctx,o/"evidence_contexts.csv")
    if ref_review and Path(ref_review).exists():
        rr=read(ref_review);rr=rr[rr.candidate_id.isin(d.candidate_id)].drop(columns=["score","rank"],errors="ignore")
        write(rr,o/"reference_suggestions_no_scores.csv")
    # Independent extraction benchmark: no candidate pool consulted when sampling.
    docs,_=corpus(corpus_path);rng=np.random.default_rng(seed+1);passages=[]
    for w in mm["config"]["windows"]:
        groups={}
        for doc in docs:
            if w["start"]<=doc["year"]<=w["end"]:groups.setdefault(doc["source"],[]).append(doc)
        for g in groups.values():rng.shuffle(g)
        # Round-robin sources; one randomly positioned short passage per selected article.
        sources=sorted(groups);rng.shuffle(sources);selected=[]
        while sources and len(selected)<passages_per_window:
            active=[]
            for s in sources:
                if groups[s] and len(selected)<passages_per_window:selected.append(groups[s].pop())
                if groups[s]:active.append(s)
            sources=active
        for doc in selected:
            ss=sentences(doc["text"])
            if not ss:continue
            i=int(rng.integers(len(ss)));p=" ".join(ss[i:i+3])
            passages.append({"passage_id":ident(w["id"],doc["doc_id"],i),"window":w["id"],"year":doc["year"],"source":doc["source"],"url":doc["url"],"doc_id":doc["doc_id"],"text":p})
    write(passages,o/"independent_passages.csv",["passage_id","window","year","source","url","doc_id","text"])
    write([],o/"independent_positive_types_TEMPLATE.csv",["window","term","passage_id","innovation_type","evidence","prior_evidence"])
    dump({"features_dir":str(f.resolve()),"mine_dir":str(m.resolve()),"feature_sha256":fm["features_sha256"],"queue_sha256":sha(q),"corpus_sha256":sha(corpus_path),"n_candidates":len(d),"n_independent_passages":len(passages),"status":"unannotated; not gold"},o/"manifest.json")
    return o

def validate_frame(p,q,require_all=True):
    df=read(p);require(df,GOLD_FIELDS)
    keys=["candidate_id","window","term"]
    if df.candidate_id.duplicated().any():raise ValueError(f"Duplicate IDs in {p}")
    expected=set(map(tuple,q[keys].to_numpy()));got=set(map(tuple,df[keys].to_numpy()))
    if got!=expected:raise ValueError(f"{p}: missing, extra or altered frozen candidate IDs/terms")
    if not set(df.label)<=set(LABELS)|{""}:raise ValueError(f"Invalid labels in {p}")
    if require_all and (df.label.str.strip()=="").any():raise ValueError(f"Complete all labels in {p}; choose uncertain when evidence insufficient")
    return df

def compare_annotations(packet):
    o=Path(packet);q=read(o/"queue.csv")
    A=o/"annotator_A.csv";B=o/"annotator_B.csv"
    a=validate_frame(A,q);b=validate_frame(B,q)
    d=a.merge(b,on=["candidate_id","window","term"],suffixes=("_A","_B"),validate="one_to_one")
    write(d[d.label_A!=d.label_B],o/"disagreements.csv")
    report=agreement(A,B);dump(report,o/"agreement.json");return report

def freeze_gold(packet,feature_dir,output,single_annotator=False):
    """No automatic majority vote: human fills adjudication.csv and confirms."""
    o,f,output=map(Path,(packet,feature_dir,output));meta=jsonread(o/"manifest.json")
    if sha(o/"queue.csv")!=meta["queue_sha256"] or sha(f/"features.csv")!=meta["feature_sha256"]:raise ValueError("Frozen queue or features changed")
    q=read(o/"queue.csv")
    if single_annotator:
        validate_frame(o/"annotator_A.csv",q);agr={"status":"single annotator, no inter-annotator agreement"}
    else:agr=compare_annotations(o)
    d=validate_frame(o/"adjudication.csv",q)
    if (d.loc[d.label!="uncertain","adjudication_note"].str.strip()=="").any():raise ValueError("Document manual decision in adjudication_note for each non-uncertain label")
    if output.exists():raise FileExistsError(f"Gold already exists; preserve it or choose a versioned new file: {output}")
    # Reuse original validation, including evidence/date and family-disjoint class feasibility.
    g=gold_frame(f/"features.csv",o/"adjudication.csv");sp,removed=strict_split(g)
    write(d,output,GOLD_FIELDS)
    report={"gold_sha256":sha(output),"features_sha256":meta["feature_sha256"],"annotation_packet":str(o.resolve()),"annotation_mode":"single" if single_annotator else "double+adjudication","agreement":agr,"label_counts":{k:int(v) for k,v in d.label.value_counts().items()},"eligible_counts_after_family_exclusions":{k:{"n":len(v),"positive":int(v.y.sum())} for k,v in sp.items()},"overlap_excluded":len(removed)}
    dump(report,output.with_name(output.stem+"_manifest.json"))
    return report
