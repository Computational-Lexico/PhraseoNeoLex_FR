import unittest,tempfile
from pathlib import Path
import pandas as pd
from phraseoneolex_fr.io import write,read,sha,eligible_reference,entries,GOLD_FIELDS
from phraseoneolex_fr.resources import prepare_corpus,lg_catalog,rl_catalog,build_catalog
from phraseoneolex_fr.mwe_prior import fit_parseme,score_contexts
from phraseoneolex_fr.real_gold import prepare_packets,validate_frame,freeze_gold
from phraseoneolex_fr.pipeline import mine,enrich
class RealAdapters(unittest.TestCase):
 def test_corpus(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);src=p/'src.csv'
   write([dict(author='a',title='t',date='2024-01-01',content="Il prend la parole.",url='https://www.lefigaro.fr/x',content_tok='Il prend la parole .')],src)
   previous=sha(src);a=prepare_corpus(src,p/'ready.csv',p/'audit.json')
   self.assertEqual(a['source_counts'],{'lefigaro.fr':1});self.assertEqual(sha(src),previous);self.assertEqual(a['text_column'],'content')
 def test_lg(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)
   (p/'expr.txt').write_text('ID=E_C_1;status=completed\nlexical-info=[cat="expr",exprF=[expr=[notperm=[complete="<E> avoir sur le coeur"]]]]\nargs=()\nID=V_C_2\nlexical-info=[cat="verb",verb=[lemma="manger"]]\nargs=()\n',encoding='utf8')
   r,stats=lg_catalog(p);self.assertEqual(len(r),1);self.assertEqual(r[0]['form'],'avoir sur le coeur');self.assertEqual(r[0]['attested_year'],2011)
 def test_rl(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)
   tables={'01-lsnodes.csv':[dict(id='n1',entry='e1',lexnum='I'),dict(id='n2',entry='e2',lexnum='I')],
   '02-lsentries.csv':[dict(id='e1',name='prendre la parole',addtoname=''),dict(id='e2',name='table',addtoname='')],
   '06-lsgramcharac-rel.csv':[dict(node='n1',phraseolostruc='V N',POS='verb'),dict(node='n2',phraseolostruc='',POS='N')],
   '13-lsdef.csv':[dict(node='n1',def_HTML='<b>parler</b>')],
   '10-lssemlabel-rel.csv':[dict(node='n1',label='label1')]}
   for name,rows in tables.items():pd.DataFrame(rows).to_csv(p/name,index=False,sep='\t')
   r=rl_catalog(p);self.assertEqual(len(r),1);self.assertEqual(r[0]['gloss'],'parler');self.assertEqual(r[0]['attested_year'],2025)
 def test_parseme(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);s='# global.columns = ID FORM LEMMA UPOS XPOS FEATS HEAD DEPREL DEPS MISC PARSEME:MWE\n'
   for i in range(5):
    s+='1\tprendre\tprendre\tVERB\t_\t_\t0\troot\t_\t_\t1:VID\n2\tla\tle\tDET\t_\t_\t3\tdet\t_\t_\t1\n3\tparole\tparole\tNOUN\t_\t_\t1\tobj\t_\t_\t1\n4\tici\tici\tADV\t_\t_\t1\tadvmod\t_\t_\t*\n\n'
   for k in ('train','dev','test'):(p/f'{k}.cupt').write_text(s,encoding='utf8')
   r=fit_parseme(p,p/'out');self.assertEqual(r['test']['n_positive'],5)
   write([dict(candidate_id='x',period='target',text='prendre la parole ici',start=0,end=17,term='prendre la parole')],p/'c.csv')
   score_contexts(p/'c.csv',p/'out/mwe_prior.joblib',p/'s.csv');self.assertEqual(len(read(p/'s.csv')),1)
 def test_packet(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);m=mine('data/demo/corpus_fr.csv','data/demo/demo_config.json',p/'m')
   f=enrich(m,'data/demo/reference.csv',p/'f')
   q=prepare_packets(f,m,'data/demo/corpus_fr.csv',None,p/'q',n=2,passages_per_window=2)
   self.assertTrue((q/'independent_passages.csv').exists())
   self.assertTrue((read(q/'annotator_A.csv').label=='').all())
   with self.assertRaises(ValueError):validate_frame(q/'annotator_A.csv',read(q/'queue.csv'))
 def test_freeze_human_fixture(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);m=mine('data/demo/corpus_fr.csv','data/demo/demo_config.json',p/'m')
   f=enrich(m,'data/demo/reference.csv',p/'f')
   q=prepare_packets(f,m,'data/demo/corpus_fr.csv',None,p/'q',n=1000,passages_per_window=1)
   blank=read(q/'annotator_A.csv')
   gd=read('data/demo/gold.csv').set_index('candidate_id')
   for i,r in blank.iterrows():
    if r.candidate_id in gd.index:
     for field in GOLD_FIELDS[3:]:blank.loc[i,field]=gd.loc[r.candidate_id,field]
     blank.loc[i,'adjudication_note']='Synthetic test fixture, not evidence'
    else:blank.loc[i,'label']='uncertain'
   for fn in ('annotator_A.csv','annotator_B.csv','adjudication.csv'):write(blank,q/fn,GOLD_FIELDS)
   r=freeze_gold(q,f,p/'gold.csv');self.assertEqual(r['eligible_counts_after_family_exclusions']['test']['n'],6)
   self.assertEqual(r['gold_sha256'],sha(p/'gold.csv'))
   with self.assertRaises(FileExistsError):freeze_gold(q,f,p/'gold.csv')
if __name__=='__main__':unittest.main()
