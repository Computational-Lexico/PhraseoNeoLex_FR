"""Loss-aware adapters for the user's REAL corpus and reference resources.
Dates are snapshot availability bounds, not claimed first attestations.
"""
from pathlib import Path
from collections import Counter,defaultdict
from urllib.parse import urlsplit
import csv,html,re,hashlib
import pandas as pd
from .io import ENTRY_FIELDS,txt_catalog,rdf_catalog,norm,ident,write,dump,require,sha,read,corpus
from .discovery import TOKEN
LG_URL="https://igm.univ-mlv.fr/~tolone/recherche.php"
RL_URL="https://doi.org/10.82270/lexical-system-fr/v3.2"
def clean(x):
    return " ".join(html.unescape(re.sub(r"<[^>]*>"," ",str(x))).split())
def multi(x):
    return bool(re.fullmatch(r"[\wÀ-ÿœŒ'’ -]+", x)) and len(TOKEN.findall(x))>=2 and not re.search(r"\d|\b(?:N[0-9]|Adj|Ddef|Dnum|Prép|Nhum|Ppv)\b",x)
def record(source,localid,form,y="",gloss="",pivots="",cats=""):
    return dict(entry_id=source+"_"+ident(localid,norm(form)),form=form,gloss=gloss,pivots=pivots,categories=cats,attested_year=y,source=source+":"+str(localid))
def publisher(url):
    try:
        h=urlsplit(url if "://" in url else "//"+url).hostname or ""
        return re.sub(r"^www\.","",h.casefold()) or "unknown"
    except ValueError:return "unknown"
def prepare_corpus(src,dst,audit_path,genre=None):
    """Preserve originals, enrich source from URL and keep raw text."""
    src,dst=Path(src),Path(dst)
    if src.resolve()==dst.resolve():raise ValueError("Output must be different from input")
    df=read(src);require(df,["content","url"])
    if not any(k in df for k in ("year","date_parsed","date","published_at")):raise ValueError("Missing date")
    fallback=df["url"].map(publisher)
    if "url_norm" in df:
        fallback=fallback.where(fallback!="unknown",df.url_norm.map(publisher))
    if "source" not in df:df["source"]=fallback
    else:df["source"]=df.source.where(~df.source.isin(["","unknown"]),fallback)
    if "genre" not in df:df["genre"]=genre or "unknown"
    if genre:df["genre"]=df.genre.where(~df.genre.isin(["","unknown"]),genre)
    dst.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(dst,index=False,encoding="utf-8-sig")
    docs,audit=corpus(dst)
    audit.update({"original_path":str(src),"original_sha256":sha(src),"source_rule":"original source or URL hostname; inspect subdomains","genre_rule":genre or "unknown unless original metadata","source_counts":dict(Counter(d["source"] for d in docs))})
    dump(audit,audit_path)
    write([{"year":y,"source":s,"documents":n} for (y,s),n in sorted(Counter((d["year"],d["source"]) for d in docs).items())],Path(audit_path).with_name("year_source.csv"))
    return audit

def rl_table(root,name,columns):
    p=root/name
    # RL-fr documentation specifies tab-delimited UTF-8 exports.
    d=pd.read_csv(p,sep="\t",dtype=str,keep_default_na=False,encoding="utf-8-sig")
    require(d,columns);return d

def rl_catalog(root):
    root=Path(root)
    n=rl_table(root,"01-lsnodes.csv",["id","entry","lexnum"])
    e=rl_table(root,"02-lsentries.csv",["id","name","addtoname"])
    g=rl_table(root,"06-lsgramcharac-rel.csv",["node","phraseolostruc","POS"])
    names={r.id:(r.addtoname,r.name) for r in e.itertuples()}
    gr=defaultdict(list)
    for r in g.to_dict("records"):gr[r["node"]].append(r)
    defs=defaultdict(list); labels=defaultdict(list)
    if (root/"13-lsdef.csv").exists():
        for r in rl_table(root,"13-lsdef.csv",["node","def_HTML"]).to_dict("records"):
            if r["def_HTML"]:defs[r["node"]].append(clean(r["def_HTML"]))
    if (root/"10-lssemlabel-rel.csv").exists():
        for r in rl_table(root,"10-lssemlabel-rel.csv",["node","label"]).to_dict("records"):
            if r["label"]:labels[r["node"]].append("RL-label:"+r["label"])
    rows=[]
    # Only grammatical locutions with a multiword canonical surface, not every graph node.
    for r in n.itertuples():
        if r.lexnum=="0" or r.entry not in names:continue
        gram=[x for x in gr[r.id] if x["phraseolostruc"].strip() not in ("","[]","NULL","null")]
        if not gram:continue
        prefix,name=names[r.entry];prefix=clean(prefix)
        form=clean((prefix+("" if prefix.endswith(("'","’","-")) else " ") if prefix else "")+name)
        if not multi(form):continue
        cats=sorted(set(labels[r.id]+["RL-POS:"+x["POS"] for x in gram]+["RL-structure:"+x["phraseolostruc"] for x in gram]))
        rows.append(record("RLfr3.2",r.id,form,2025," | ".join(sorted(set(defs[r.id]))),cats=" | ".join(cats)))
    if not rows:raise ValueError("No RL-fr locutions imported; check structure codes and headers")
    return rows

def lg_catalog(root):
    """LGLex 3.4 plain-text lexical-info/complete fields (Tolone 2012).
    Skip unresolved variable templates, never convert bare verbs to MWEs.
    """
    rows=[];stats=Counter();root=Path(root)
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() in {".xml",".csv",".pdf",".zip",".gz",".jpg",".png",".xls",".xlsx",".dtd"}:continue
        try:t=p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:t=p.read_text(encoding="cp1252")
            except UnicodeDecodeError:continue
        for match in re.finditer(r"(?ms)^\s*ID=([^;\s]+)[^\n]*\n(.*?)(?=^\s*ID=|\Z)",t):
            lid,body=match.groups()
            if "lexical-info" not in body:continue
            lexi=re.split(r"(?m)^\s*(?:args|all-constructions|example)\s*=",body.split("lexical-info",1)[1])[0]
            category=re.search(r'cat\s*=\s*"([^"]+)"',lexi)
            cat=category.group(1) if category else "unknown"
            stats["records_seen"]+=1
            if cat not in {"expr","adv","noun","nom","N","prednoun"}:continue
            matches=re.findall(r'complete\s*=\s*"([^"]+)"',lexi)
            if not matches:stats["missing_complete"]+=1
            for raw in matches:
                # <E> is an explicit empty element in the documented format.
                f=" ".join(raw.replace("<E>","").split())
                if not multi(f) or any(x in f for x in "<>+()[]:/"):stats["nonliteral_or_singleword"]+=1;continue
                rows.append(record("LGLex3.4",lid,f,2011,cats="LG:"+cat+" | table:"+lid))
    rows=list({r["entry_id"]:r for r in rows}.values())
    stats["literal_multiword_entries"]=len(rows)
    if not rows:raise ValueError(f"No supported literal LGLex text entries found in {root}; inspect actual files and convert only verified complete forms")
    return rows,dict(stats)

def build_catalog(reference_dir,catalog_path,report_dir,txt_year=None,rdf_year=None):
    root=Path(reference_dir);report_dir=Path(report_dir);report_dir.mkdir(parents=True,exist_ok=True)
    # Keep IDs and senses separate; provenance retains membership of each resource.
    groups={};errors={};details={}
    def attempt(key,fn):
        try:
            rows=fn();groups[key]=[r for r in rows if multi(r["form"])]
        except (ValueError,KeyError,OSError,UnicodeError) as ex:errors[key]=str(ex)
    attempt("idioms",lambda:txt_catalog(root/"idioms_merged_fr.txt",txt_year))
    attempt("ontology",lambda:rdf_catalog(root/"expressions_fr_ontology.ttl",rdf_year))
    def lg():
        result,stat=lg_catalog(root/"lglex-3.4");details["LGLex"]=stat;return result
    attempt("LGLex",lg)
    attempt("RL-fr",lambda:rl_catalog(root/"ls-fr-V3.2"))
    rows=list({r["entry_id"]:r for x in groups.values() for r in x}.values())
    if not rows:raise ValueError(f"No reference entries imported: {errors}")
    write(rows,catalog_path,ENTRY_FIELDS)
    stat={k:{"records":len(v),"distinct_normalized_forms":len({norm(r["form"]) for r in v}),"dated":sum(bool(r["attested_year"]) for r in v)} for k,v in groups.items()}
    files=[]
    for p in sorted(root.rglob("*")):
        if p.is_file() and p!=Path(catalog_path) and p.name!=".gitkeep":
            files.append({"file":str(p.relative_to(root)),"bytes":p.stat().st_size})
    write(files,report_dir/"resource_inventory.csv",["file","bytes"])
    report={"sources":stat,"errors":errors,"details":details,"total_entries":len(rows),"distinct_normalized_forms":len({norm(r["form"]) for r in rows}),"catalog_sha256":sha(catalog_path),"snapshot_policy":"LGLex 3.4: 2011; RL-fr 3.2: 2025; others undated unless explicitly documented. Not first attestations.","sources_not_imported_as_independent_lexicons":["tables-3.4: parent of LGLex (retain for validation)","lglex-lefff-3.4: derived","LG-LMF.xml: mainly simple verbs"],"source_urls":{"LGLex":LG_URL,"RL-fr":RL_URL}}
    dump(report,report_dir/"catalog_report.json")
    return report

def retrospective_matches(feature_dir,reference,out,k=5):
    """All-snapshot exploratory retrieval, separate from model evaluation."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from .io import entries
    import numpy as np
    es=entries(reference)
    if not es:raise ValueError("Empty catalog")
    f=pd.read_csv(Path(feature_dir)/"features.csv")
    v=TfidfVectorizer(analyzer="char",ngram_range=(2,4),dtype=np.float32)
    X=v.fit_transform([norm(e["form"]) for e in es]);Q=v.transform(f.term)
    rows=[]
    for i,r in enumerate(f.itertuples()):
        scores=(Q[i]@X.T).toarray()[0]
        idx=np.argsort(-scores,kind="stable")[:k]
        for rank,j in enumerate(idx,1):
            e=es[j]
            if scores[j]<=0:continue
            rows.append(dict(candidate_id=r.candidate_id,window=r.window,term=r.term,rank=rank,entry_id=e["entry_id"],reference_form=e["form"],snapshot_year=e["attested_year"],source=e["source"],categories=e["categories"],gloss=e["gloss"],score=float(scores[j]),use="retrospective_review_only"))
    write(rows,out,["candidate_id","window","term","rank","entry_id","reference_form","snapshot_year","source","categories","gloss","score","use"])
    return rows
