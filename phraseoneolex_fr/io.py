"""Corpus and reference schema. Strict decoding and stable identifiers."""
import hashlib,json,re,unicodedata
from pathlib import Path
import pandas as pd
import numpy as np
ENTRY_FIELDS=["entry_id","form","gloss","pivots","categories","attested_year","source"]
GOLD_FIELDS=["candidate_id","window","term","family_id","label","canonical_id","first_evidence_year","prior_evidence","evidence","meaning","adjudication_note"]
LABELS=("new_form","new_variant","new_sense","established","free_combination","nonce_variant","noise","uncertain")
POSITIVE=set(LABELS[:3])
MOJIBAKE=re.compile(r"Ã[\x80-\xbf]|â€|\ufffd|\x00")
def norm(s):return " ".join(unicodedata.normalize("NFC",str(s)).casefold().replace("’","'").split())
def ident(*args):return hashlib.sha256("\0".join(map(str,args)).encode()).hexdigest()[:20]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def read(p,encoding="utf-8-sig"):return pd.read_csv(p,dtype=str,keep_default_na=False,encoding=encoding)
def write(rows,p,cols=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    (pd.DataFrame(rows,columns=cols) if cols is not None else pd.DataFrame(rows)).to_csv(p,index=False,encoding="utf-8-sig")
def dump(o,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
def jsonread(p):return json.loads(Path(p).read_text(encoding="utf8"))
def require(df,cols):
    missing=set(cols)-set(df.columns)
    if missing:raise ValueError(f"Missing columns: {sorted(missing)}")
def year(v):
    if v is None or str(v).strip()=="":return None
    s=str(v).strip()
    if re.fullmatch(r"\d{4}(?:\.0+)?",s):return int(float(s))
    # ISO / date with a recognizable 4-digit year (no inference from 2 digits).
    m=re.search(r"(?<!\d)(?:18|19|20)\d{2}(?!\d)",s)
    return int(m.group()) if m else None
def corpus(path,encoding="utf-8-sig",text_col=None,allow_tokenized=False):
    df=read(path,encoding);col=text_col or next((c for c in ("content","text","sentence","content_tok") if c in df),None)
    if col not in df:raise ValueError("CSV needs content/text/sentence/content_tok.")
    if col=="content_tok" and not allow_tokenized:raise ValueError("Raw content preferred; pass --allow-tokenized explicitly for reconstructed text.")
    rows=[];duplicates=0;bad=[];missing_dates=0;seen=set();ids=set()
    # Deduplicate exact normalized documents keeping earliest verified observed year.
    records=[]
    for ix,r in enumerate(df.to_dict("records")):
        text=unicodedata.normalize("NFC",r[col])
        if MOJIBAKE.search(text):bad.append(ix);continue
        if not text.strip():continue
        y=next((year(r[k]) for k in ("year","date_parsed","date","published_at") if r.get(k) and year(r[k]) is not None),None)
        if y is None:missing_dates+=1;continue
        if not 1800<=y<=2100:raise ValueError("Implausible year")
        records.append((y,ix,r,text))
    if bad:raise ValueError(f"Possible encoding corruption at rows {bad[:10]} ({len(bad)} total); recover original file, never decode with errors=ignore.")
    for y,ix,r,t in sorted(records,key=lambda item:(item[0],item[1])):
        key=norm(t)
        if key in seen:duplicates+=1;continue
        seen.add(key);url=r.get("url","")
        did=r.get("doc_id") or ident(url,key)
        if did in ids:raise ValueError(f"Non-identical articles share doc_id: {did}")
        ids.add(did);rows.append(dict(doc_id=did,year=y,source=r.get("source") or r.get("media") or "unknown",genre=r.get("genre") or "unknown",url=url,text=t))
    if not rows:raise ValueError("No dated, valid articles")
    return rows,{"input_rows":len(df),"dated_unique_docs":len(rows),"duplicate_documents":duplicates,"missing_date_excluded":missing_dates,"text_column":col,"reconstructed_tokenization":col=="content_tok","corpus_sha256":sha(path),"unknown_source":sum(r["source"]=="unknown" for r in rows),"year_counts":{str(k):sum(r["year"]==k for r in rows) for k in sorted({r["year"] for r in rows})}}
def txt_catalog(path,reference_year=None,encoding="utf-8-sig"):
    rows=[]
    for line in Path(path).read_text(encoding=encoding).splitlines():
        if not line.strip():continue
        if MOJIBAKE.search(line):raise ValueError("Reference encoding issue")
        f=line.strip();rows.append(dict(entry_id="fr_"+ident(norm(f)),form=f,gloss="",pivots="",categories="",attested_year=reference_year or "",source=str(path)))
    return list({r["entry_id"]:r for r in rows}.values())
def rdf_catalog(path,reference_year=None):
    from rdflib import Graph,RDF,RDFS,SKOS,Literal
    g=Graph();g.parse(str(path));local=lambda u:str(u).rsplit("#",1)[-1].rsplit("/",1)[-1]
    classes={"ExpressionIdiomatique","LexicalEntry","IdiomaticExpression","MultiwordExpression"}
    rows=[]
    def label(o):return next(iter(map(str,g.objects(o,RDFS.label))),local(o))
    for s in sorted({s for s,o in g.subject_objects(RDF.type) if local(o) in classes},key=str):
        forms=[str(x) for x in g.objects(s,RDFS.label) if isinstance(x,Literal) and (not x.language or x.language.startswith("fr"))]
        if not forms:
            forms=[str(x) for p,o in g.predicate_objects(s) if local(p)=="canonicalForm" for q,x in g.predicate_objects(o) if local(q)=="writtenRep" and isinstance(x,Literal) and (not x.language or x.language.startswith("fr"))]
        if not forms:continue
        cats=[];piv=[];gloss=[]
        for p,o in g.predicate_objects(s):
            k=local(p)
            if k in {"hasKeyword","hasPivot","hasLexicalPivot"}:piv.append(label(o))
            if k in {"hasSemanticCategory","semanticCategory"}:cats.append(label(o))
            if k in {"definition","gloss"} and isinstance(o,Literal):gloss.append(str(o))
            if k=="sense":gloss.extend(str(v) for q,v in g.predicate_objects(o) if local(q) in {"definition","gloss"} and isinstance(v,Literal))
        rows.append(dict(entry_id="fr_"+ident(str(s)),form=forms[0],gloss=" | ".join(sorted(set(gloss))),pivots=" | ".join(sorted(set(piv))),categories=" | ".join(sorted(set(cats))),attested_year=reference_year or "",source=str(s)))
    if not rows:raise ValueError("No matching RDF entries; inspect actual ontology schema")
    return rows
def entries(path):
    if not path:return []
    df=read(path);require(df,ENTRY_FIELDS);rows=df.to_dict("records")
    if len({r["entry_id"] for r in rows})!=len(rows):raise ValueError("Duplicate reference entry_id")
    for r in rows:
        if not r["entry_id"] or not r["form"] or not r["source"]:raise ValueError("Invalid reference")
        r["attested_year"]=year(r["attested_year"])
    return rows
def eligible_reference(es,start,allow_undated=False):
    return [e for e in es if (e["attested_year"] is not None and e["attested_year"]<start) or (allow_undated and e["attested_year"] is None)]
def merge_catalogs(a,b):
    # Preserve TXT canonical ID, enrich only a uniquely matched form; ambiguous senses remain separate.
    index={}
    for e in b:index.setdefault(norm(e["form"]),[]).append(e)
    used=set();out=[]
    for e in a:
        r=dict(e);hits=index.get(norm(e["form"]),[])
        if len(hits)==1:
            t=hits[0];used.add(t["entry_id"])
            for f in ("gloss","categories","pivots"):
                if not r[f]:r[f]=t[f]
            r["source"]+=" | "+t["source"]
            # Use conservative date: enrichment is not known earlier than either snapshot.
            ys=[year(r["attested_year"]),year(t["attested_year"])]
            r["attested_year"]=max(ys) if all(y is not None for y in ys) else ""
        out.append(r)
    ids={r["entry_id"] for r in out};out.extend(e for e in b if e["entry_id"] not in used|ids);return out
def validate_config(c):
    w=c["windows"]
    if [v["id"] for v in w]!=["train","dev","test"]:raise ValueError("Use chronological train/dev/test windows in order.")
    for v in w:
        if not v["history_start"]<v["start"]<=v["end"]:raise ValueError("Invalid historical/target range")
    if any(a["end"]>=b["start"] for a,b in zip(w,w[1:])):raise ValueError("Overlapping target windows")
    if not (2<=c["n_min"]<=c["n_max"]<=10):raise ValueError("Candidate lengths must be 2–10")
    for k in ("min_freq","min_docs","max_candidates","max_contexts_per_period","min_semantic_docs","permutations","clusters","retrieval_k"):
        if c[k]<1:raise ValueError(f"{k} must be positive")
    return c
