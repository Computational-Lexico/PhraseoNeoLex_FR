import unittest,tempfile,json
from pathlib import Path
import numpy as np
import pandas as pd
from phraseoneolex_fr.io import *
from phraseoneolex_fr.discovery import grams,scan,logratio
from phraseoneolex_fr.semantic import Offline,apd,drift,bh
from phraseoneolex_fr.pipeline import mine,enrich,annotation_queue
from phraseoneolex_fr.ranking import run,strict_split,coverage,agreement,PairRanker
class Core(unittest.TestCase):
    def test_true_contiguity(self):
        gs=[x[0] for x in grams("prendre une décision",2,3)]
        self.assertIn("prendre une décision",gs)
        self.assertNotIn("prendre décision",gs)
        self.assertNotIn("chat chien",[x[0] for x in grams("chat, chien",2,2)])
    def test_reference_cutoff(self):
        e=[{"attested_year":2014},{"attested_year":2020},{"attested_year":None}]
        self.assertEqual(len(eligible_reference(e,2018)),1)
        self.assertEqual(len(eligible_reference(e,2018,True)),2)
    def test_date_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"c.csv";write([{"content":"Même texte.","date":"2024"},{"content":"Même texte.","date":"2015"},{"content":"Sans date.","date":""}],p)
            docs,a=corpus(p)
            self.assertEqual(len(docs),1);self.assertEqual(docs[0]["year"],2015);self.assertEqual(a["missing_date_excluded"],1)
    def test_mojibake(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"c.csv";write([{"content":"FranÃ§ais","date":"2015"}],p)
            with self.assertRaises(ValueError):corpus(p)
    def test_future_excluded(self):
        c=jsonread("data/demo/demo_config.json");docs,_=corpus("data/demo/corpus_fr.csv");w=c["windows"][0]
        a,_,_,_=scan(docs,w,c)
        b,_,_,_=scan([r for r in docs if r["year"]<=w["end"]],w,c)
        self.assertEqual([(r["term"],r["target_freq"],r["history_freq"]) for r in a],[(r["term"],r["target_freq"],r["history_freq"]) for r in b])
    def test_apd(self):
        a=np.array([[1.,0.],[1,0.]])
        self.assertAlmostEqual(apd(a,a),0);self.assertAlmostEqual(apd(a,np.array([[0.,1.]])),1)
        self.assertTrue(np.allclose(bh([.01,.04,.03]),[.03,.04,.04]))
    def test_drift_matched(self):
        rows=[];vec=[]
        for p,v in [("history",[1,0]),("target",[0,1])]:
            for i in range(5):rows.append(dict(period=p,source="Journal",genre="news"));vec.append(v)
        d,ex=drift(rows,np.array(vec),min_docs=3,k=2,permutations=9)
        self.assertEqual(d["sem_available"],1);self.assertEqual(d["matched_source_genre"],1);self.assertGreater(d["js_divergence"],.1)
        d,_=drift(rows[:5],np.array(vec[:5]),min_docs=3)
        self.assertEqual(d["sem_available"],0)
    def test_family_holdout(self):
        d=pd.DataFrame([{"candidate_id":str(i),"window":w,"term":t,"family_id":f,"canonical_id":"","y":y} for i,(w,t,f,y) in enumerate([
          ("train","old","overlap",0),("train","a","a",0),("train","b","b",1),("dev","c","c",0),("dev","d","d",1),("test","new","overlap",1),("test","e","e",0)])])
        parts,removed=strict_split(d);self.assertEqual(len(removed),1);self.assertNotIn("overlap",set(parts["train"].family_id))
    def test_offline_encoder(self):
        z=Offline().encode(["un beau jardin"],[(3,7)]);self.assertEqual(z.shape,(1,1024));self.assertAlmostEqual(float(np.linalg.norm(z)),1,places=5)
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);m=mine("data/demo/corpus_fr.csv","data/demo/demo_config.json",p/"mine");f=enrich(m,"data/demo/reference.csv",p/"features")
            self.assertTrue((f/"screening.csv").exists())
            rows=annotation_queue(f,p/"queue.csv",3);self.assertGreater(len(rows),0)
            out=run(f,"data/demo/gold.csv",p/"train");self.assertIn("pairwise_full",[r["model"] for r in out])
            cov=coverage(f/"features.csv","data/demo/independent_gold.csv");self.assertLess(cov["candidate_recall"],1)
            self.assertTrue((p/"train/ranked_test_candidates.csv").exists())
if __name__=="__main__":unittest.main()
