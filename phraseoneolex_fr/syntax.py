"""Actual dependency features when a French spaCy model is available."""
from collections import Counter
import numpy as np
def syntax_features(rows,nlp=None):
    if nlp is None:return {"syntax_available":0,"dependency_connected":np.nan,"internal_dep_ratio":np.nan,"pos_pattern_consistency":np.nan,"nominal_pattern_ratio":np.nan,"verbal_pattern_ratio":np.nan,"lemma_variation_ratio":np.nan}
    pos=Counter();lemmas=set();connected=[];edges=[];nominal=[];verbal=[]
    for r,doc in zip(rows,nlp.pipe([r["text"] for r in rows],batch_size=32)):
        a,b=int(r["start"]),int(r["end"])
        toks=[t for t in doc if t.idx<b and t.idx+len(t.text)>a and not t.is_space]
        if not toks:continue
        ix={t.i for t in toks};arcs=[(t.i,t.head.i,t.dep_) for t in toks if t.head.i in ix and t.i!=t.head.i]
        adjacency={i:set() for i in ix}
        for u,v,_ in arcs:adjacency[u].add(v);adjacency[v].add(u)
        seen=set();todo=[next(iter(ix))]
        while todo:
            u=todo.pop()
            if u not in seen:seen.add(u);todo.extend(adjacency[u]-seen)
        connected.append(float(len(seen)==len(ix)));edges.append(len(arcs)/max(len(ix)-1,1))
        pattern=tuple(t.pos_ for t in toks);pos[pattern]+=1;lemmas.add(tuple(t.lemma_.casefold() for t in toks))
        nominal.append(float(any(t.pos_ in ("NOUN","PROPN") for t in toks) and any(dep in ("amod","nmod","compound","flat","fixed") for _,_,dep in arcs)))
        verbal.append(float(any(t.pos_=="VERB" for t in toks) and any(dep.split(":")[0] in ("obj","obl","compound","fixed") for _,_,dep in arcs)))
    if not connected:return syntax_features([],None)
    return {"syntax_available":1,"dependency_connected":float(np.mean(connected)),"internal_dep_ratio":float(np.mean(edges)),"pos_pattern_consistency":max(pos.values())/sum(pos.values()),"nominal_pattern_ratio":float(np.mean(nominal)),"verbal_pattern_ratio":float(np.mean(verbal)),"lemma_variation_ratio":len(lemmas)/sum(pos.values())}
