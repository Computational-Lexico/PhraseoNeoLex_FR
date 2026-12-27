"""CLI: python -m phraseoneolex_fr --help."""
import argparse
from pathlib import Path
from .io import *
from .pipeline import mine,enrich,annotation_queue
from .ranking import run,coverage,agreement
def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="cmd",required=True)
    q=s.add_parser("audit");q.add_argument("--corpus",required=True);q.add_argument("--encoding",default="utf-8-sig");q.add_argument("--text-col");q.add_argument("--allow-tokenized",action="store_true");q.add_argument("--out",required=True)
    q=s.add_parser("catalog");q.add_argument("--input",required=True);q.add_argument("--format",choices=["txt","rdf"],default="txt");q.add_argument("--reference-year",type=int);q.add_argument("--encoding",default="utf-8-sig");q.add_argument("--out",required=True)
    q=s.add_parser("mine");q.add_argument("--corpus",required=True);q.add_argument("--config",default="configs/research.json");q.add_argument("--out",required=True);q.add_argument("--encoding",default="utf-8-sig");q.add_argument("--text-col");q.add_argument("--allow-tokenized",action="store_true")
    q=s.add_parser("enrich");q.add_argument("--mine-dir",required=True);q.add_argument("--reference");q.add_argument("--out",required=True);q.add_argument("--encoder",choices=["offline","transformer"],default="offline");q.add_argument("--syntax-model");q.add_argument("--allow-undated-reference",action="store_true");q.add_argument("--parseme-model");q.add_argument("--retrospective-all-reference",action="store_true")
    q=s.add_parser("queue");q.add_argument("--features",required=True);q.add_argument("--out",required=True);q.add_argument("--n-per-stratum",type=int,default=40);q.add_argument("--seed",type=int,default=42)
    q=s.add_parser("train");q.add_argument("--features",required=True);q.add_argument("--gold",required=True);q.add_argument("--out",required=True);q.add_argument("--seed",type=int,default=42)
    q=s.add_parser("coverage");q.add_argument("--features",required=True);q.add_argument("--independent-gold",required=True);q.add_argument("--out",required=True)
    q=s.add_parser("agreement");q.add_argument("--a",required=True);q.add_argument("--b",required=True);q.add_argument("--out",required=True)
    a=p.parse_args()
    if a.cmd=="audit":
        _,o=corpus(a.corpus,a.encoding,a.text_col,a.allow_tokenized);dump(o,a.out);print(o)
    elif a.cmd=="catalog":
        rows=txt_catalog(a.input,a.reference_year,a.encoding) if a.format=="txt" else rdf_catalog(a.input,a.reference_year)
        write(rows,a.out,ENTRY_FIELDS);print("Entries:",len(rows))
    elif a.cmd=="mine":mine(a.corpus,a.config,a.out,a.encoding,a.text_col,a.allow_tokenized)
    elif a.cmd=="enrich":enrich(a.mine_dir,a.reference,a.out,a.encoder,a.syntax_model,a.allow_undated_reference,a.parseme_model,a.retrospective_all_reference)
    elif a.cmd=="queue":print("Sampled:",len(annotation_queue(a.features,a.out,a.n_per_stratum,a.seed)))
    elif a.cmd=="train":run(a.features,a.gold,a.out,a.seed)
    elif a.cmd=="coverage":
        r=coverage(Path(a.features)/"features.csv",a.independent_gold);dump(r,a.out);print(r)
    elif a.cmd=="agreement":
        r=agreement(a.a,a.b);dump(r,a.out);print(r)
if __name__=="__main__":main()
