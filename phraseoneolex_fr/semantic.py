"""Target-span representations and topic-sensitive, exploratory change evidence."""
from collections import defaultdict,Counter
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer,TfidfVectorizer
from sklearn.cluster import KMeans
from scipy.spatial.distance import jensenshannon
from .io import norm,ident
def normalize(x):
    x=np.asarray(x,dtype=np.float32);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
class Offline:
    """Fixed hashing features only: reproducible smoke proxy, not contextual neural semantics."""
    def __init__(self):self.v=HashingVectorizer(analyzer="char",ngram_range=(2,4),n_features=512,alternate_sign=False,norm="l2",dtype=np.float32)
    def encode(self,texts,spans):
        surface=[t[a:b] for t,(a,b) in zip(texts,spans)]
        # Surrounding context excludes the target itself; use marked hole.
        context=[t[:a]+" [TARGET] "+t[b:] for t,(a,b) in zip(texts,spans)]
        return normalize(np.hstack([self.v.transform(surface).toarray(),self.v.transform(context).toarray()]))
class Transformer:
    """CamemBERT target subword mean + mean contextual tokens (frozen encoder)."""
    def __init__(self,model_id,revision=None,batch_size=16,max_length=256):
        import torch
        from transformers import AutoTokenizer,AutoModel
        self.torch=torch;self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision,use_fast=True)
        if not self.tokenizer.is_fast:raise ValueError("Fast tokenizer offsets required")
        self.model=AutoModel.from_pretrained(model_id,revision=revision).to(self.device).eval()
        self.revision=getattr(self.model.config,"_commit_hash",None) or revision;self.batch=batch_size;self.max_length=max_length
    def encode(self,texts,spans):
        out=[];torch=self.torch
        for i in range(0,len(texts),self.batch):
            t=texts[i:i+self.batch];ss=spans[i:i+self.batch]
            # Character crop centered on target first, then verify every target survives actual tokenization.
            tt=[];st=[]
            for text,(a,b) in zip(t,ss):
                if not 0<=a<b<=len(text):raise ValueError("Invalid target offsets")
                lo=max(0,a-240);hi=min(len(text),b+240)
                tt.append(text[lo:hi]);st.append((a-lo,b-lo))
            e=self.tokenizer(tt,padding=True,truncation=False,return_offsets_mapping=True,return_tensors="pt")
            if e["input_ids"].shape[1]>self.max_length:
                # A smaller local context window, not truncation without checks.
                cropped=[];new=[]
                for text,(a,b) in zip(tt,st):
                    lo=max(0,a-100);hi=min(len(text),b+100);cropped.append(text[lo:hi]);new.append((a-lo,b-lo))
                tt,st=cropped,new;e=self.tokenizer(tt,padding=True,truncation=False,return_offsets_mapping=True,return_tensors="pt")
            if e["input_ids"].shape[1]>self.max_length:raise ValueError("Target/shortened context exceeds max_length; increase <=512 or inspect text.")
            offsets=e.pop("offset_mapping").numpy()
            valid=e["attention_mask"].numpy().astype(bool)&(offsets[:,:,1]>offsets[:,:,0])
            mask=np.zeros(valid.shape,dtype=bool)
            for k,(a,b) in enumerate(st):
                hit=(offsets[k,:,0]<b)&(offsets[k,:,1]>a)&valid[k]
                if not hit.any():raise ValueError("Target not encoded")
                mask[k]=hit
            with torch.no_grad():
                h=self.model(**{k:v.to(self.device) for k,v in e.items()}).last_hidden_state
                def pool(m):
                    m=torch.as_tensor(m,device=self.device).unsqueeze(-1)
                    return (h*m).sum(1)/m.sum(1).clamp(min=1)
                other=valid&~mask
                for j in range(len(other)):
                    if not other[j].any():other[j]=valid[j]
                z=torch.cat([pool(mask),pool(other)],dim=1).cpu().numpy()
            out.append(z)
            if i%(self.batch*100)==0:print("Encoded",min(i+self.batch,len(texts)),"/",len(texts),flush=True)
        return normalize(np.vstack(out))
def apd(a,b):
    # Mean all-pairs cosine distance; equivalent to mean unit-vector dot product.
    return float(np.clip(1.-normalize(a).mean(0)@normalize(b).mean(0),0,2))
def cohesion(a):
    if len(a)<2:return np.nan
    a=normalize(a);n=len(a);return float(np.clip(1-(np.dot(a.sum(0),a.sum(0))-n)/(n*(n-1)),0,2))
def bh(p):
    p=np.asarray(p,dtype=float);order=np.argsort(p);vals=p[order]*len(p)/np.arange(1,len(p)+1);out=np.empty_like(p);out[order]=np.minimum(1,np.minimum.accumulate(vals[::-1])[::-1]);return out
def drift(rows,x,min_docs=10,k=3,permutations=199,seed=42):
    """Balanced named source+genre strata if available; fallback genre explicitly flagged."""
    # When all sources unknown or sources do not overlap, use known genre if shared;
    # if neither tracked, compare as unmatched and mark confounding.
    y=np.array([r["period"]=="target" for r in rows],dtype=int)
    h=np.flatnonzero(y==0);t=np.flatnonzero(y==1)
    result={"sem_history_n":len(h),"sem_target_n":len(t),"target_dispersion":cohesion(x[t]),"historical_dispersion":cohesion(x[h]),"sem_available":0,"matched_sem_n":0,"matching_basis":"none","matched_source_genre":0,"matched_genre":0,"unmatched_semantic":0,"apd":np.nan,"centroid_distance":np.nan,"excess_apd":np.nan,"js_divergence":np.nan,"shift_p":np.nan}
    if min(len(h),len(t))<min_docs:return result,[]
    rng=np.random.default_rng(seed)
    def key(r,mode):
        if mode=="source_genre":return (r["source"],r["genre"]) if r["source"]!="unknown" else None
        if mode=="genre":return (r["genre"],) if r["genre"]!="unknown" else None
        return ("unmatched",)
    chosen=None
    for mode in ("source_genre","genre","unmatched"):
        groups=defaultdict(lambda:[[],[]])
        for i,r in enumerate(rows):
            s=key(r,mode)
            if s is not None:groups[s][y[i]].append(i)
        pairs=[]
        for s,(a,b) in sorted(groups.items()):
            n=min(len(a),len(b))
            if n:
                pairs.extend((int(i),0,str(s)) for i in rng.choice(a,n,replace=False));pairs.extend((int(i),1,str(s)) for i in rng.choice(b,n,replace=False))
        if len(pairs)>=2*min_docs:chosen=pairs;break
    if chosen is None:return result,[]
    ids=np.array([i for i,_,_ in chosen]);yy=np.array([p for _,p,_ in chosen]);strata=np.array([s for _,_,s in chosen]);z=normalize(x[ids]);a=z[yy==0];b=z[yy==1]
    result.update(sem_available=1,matched_sem_n=len(a),matching_basis=mode,matched_source_genre=int(mode=="source_genre"),matched_genre=int(mode=="genre"),unmatched_semantic=int(mode=="unmatched"),apd=apd(a,b),centroid_distance=float(1-normalize(a.mean(0)[None])[0]@normalize(b.mean(0)[None])[0]),excess_apd=float(apd(a,b)-(cohesion(a)+cohesion(b))/2))
    kk=min(k,len(np.unique(z,axis=0)))
    if kk<2:return result,[]
    labels=KMeans(n_clusters=kk,n_init=10,random_state=seed).fit_predict(z)
    def js(p):
        return float(jensenshannon(np.bincount(labels[p==0],minlength=kk)+.5,np.bincount(labels[p==1],minlength=kk)+.5,base=2)**2)
    obs=js(yy);null=[]
    for _ in range(permutations):
        yp=yy.copy()
        for s in np.unique(strata):
            ix=np.flatnonzero(strata==s);yp[ix]=rng.permutation(yp[ix])
        null.append(js(yp))
    result.update(js_divergence=obs,shift_p=(1+sum(v>=obs-1e-12 for v in null))/(permutations+1))
    ex=[dict(rows[int(i)],cluster=int(l),matching_basis=mode) for i,l in zip(ids,labels)]
    return result,ex
def metadata_text(e):
    return " ; ".join(x for x in (e["form"],e["gloss"],e["pivots"],e["categories"]) if x)
def lexical_retrieval(candidates,means,entries,encoder,k=10,chunk=128,shortlist=50):
    """Character retrieval with bounded contextual reranking."""
    if not entries:return {r["candidate_id"]:{"reference_available":0,"exact_reference":np.nan,"char_best":np.nan,"char_margin":np.nan,"semantic_form_best":np.nan,"semantic_form_margin":np.nan,"knowledge_best":np.nan,"knowledge_margin":np.nan,"knowledge_pivot_overlap":np.nan,"knowledge_metadata_available":0} for r in candidates},[]
    forms=[e["form"] for e in entries];texts=[metadata_text(e) for e in entries]
    ids={norm(f) for f in forms}
    char=TfidfVectorizer(analyzer="char",ngram_range=(1,4),dtype=np.float32,sublinear_tf=True);ex=char.fit_transform([norm(f) for f in forms])
    qx=char.transform([r["term"] for r in candidates])
    # Full character search; for large dictionaries rerank a bounded lexical
    # shortlist. This reduces neural cost and explicitly limits semantic recall.
    short=max(k,shortlist)
    pools=[]
    for i in range(len(candidates)):
        ch=(qx[i]@ex.T).toarray()[0]
        pools.append(np.argsort(-ch,kind="stable")[:min(short,len(entries))])
    use=sorted(set(int(j) for pool in pools for j in pool))
    index={j:i for i,j in enumerate(use)}
    form_vec=encoder.encode([forms[j] for j in use],[(0,len(forms[j])) for j in use])
    know_vec=encoder.encode([texts[j] for j in use],[(0,len(forms[j])) for j in use])
    form_vec=normalize(form_vec);know_vec=normalize(know_vec)
    feats={};ranks=[]
    for i,r in enumerate(candidates):
        pool=pools[i];ix=[index[int(j)] for j in pool]
        c=(qx[i]@ex[pool].T).toarray()[0]
        mz=normalize(np.asarray(means[r["candidate_id"]])[None])[0]
        f=form_vec[ix]@mz;s=know_vec[ix]@mz;sj=.5*c+.5*s
        def order(v):return np.argsort(-v,kind="stable")[:k]
        co,fo,ko=order(c),order(.5*c+.5*f),order(sj)
        e=entries[pool[ko[0]]]
        pivot=set(norm(e["pivots"].replace("|"," ")).split());words=set(r["term"].split())
        def margin(v,o):return float(v[o[0]]-v[o[1]]) if len(o)>1 else 0.
        feats[r["candidate_id"]]={"reference_available":1,"exact_reference":int(norm(r["term"]) in ids),"char_best":float(c[co[0]]),"char_margin":margin(c,co),"semantic_form_best":float((.5*c+.5*f)[fo[0]]),"semantic_form_margin":margin(.5*c+.5*f,fo),"knowledge_best":float(sj[ko[0]]),"knowledge_margin":margin(sj,ko),"knowledge_pivot_overlap":len(pivot&words)/max(len(pivot),1),"knowledge_metadata_available":int(bool(e["gloss"] or e["pivots"] or e["categories"]))}
        for method,o,v in (("char",co,c),("form_context",fo,.5*c+.5*f),("knowledge_context",ko,sj)):
            for rank,j in enumerate(o,1):
                e=entries[pool[j]]
                ranks.append({"candidate_id":r["candidate_id"],"window":r["window"],"method":method,"rank":rank,"entry_id":e["entry_id"],"reference_form":e["form"],"score":float(v[j])})
    return feats,ranks
