"""Chronological type-level candidate mining; no OOV = neologism shortcut."""
from collections import Counter,defaultdict
import heapq,math,re
import numpy as np
from .io import norm,ident
TOKEN=re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*",re.UNICODE)
STOP=set("le la les de du des à au aux et ou mais donc or ni car un une ce cette ces mon ton son notre votre leur je tu il elle nous vous ils elles en pour par avec sur dans que qui se ne pas est sont".split())
def sentences(text):
    return [m.group().strip() for m in re.finditer(r"[^.!?;\n]+[.!?;]*",text) if m.group().strip()]
def runs(s):
    buf=[]
    for m in TOKEN.finditer(s):
        if buf and not s[buf[-1][2]:m.start()].isspace():yield buf;buf=[]
        buf.append((norm(m.group()),m.start(),m.end()))
    if buf:yield buf
def grams(s,n_min=2,n_max=6):
    for ts in runs(s):
        for i in range(len(ts)):
            for n in range(n_min,n_max+1):
                if i+n<=len(ts):
                    yield " ".join(x[0] for x in ts[i:i+n]),ts[i][1],ts[i+n-1][2]
def entropy(counter):
    counts=np.array(list(counter.values()),float)
    if len(counts)<2:return 0.
    p=counts/counts.sum();return float(-sum(p*np.log(p))/np.log(len(counts)))
def logratio(a,na,b,nb):
    # target vs history smoothed rates; denominator is lexical-token count within corpus.
    return float(np.log2((a+.5)/(na+1)/((b+.5)/(nb+1))))
def scan(docs,w,c):
    hist=[r for r in docs if w["history_start"]<=r["year"]<w["start"]]
    target=[r for r in docs if w["start"]<=r["year"]<=w["end"]]
    if not hist or not target:raise ValueError(f"Empty historical or target corpus for {w['id']}")
    nlo,nhi=c["n_min"],c["n_max"];freq=Counter();df=Counter();unigram=Counter();bigram=Counter()
    denom=Counter();srcden=Counter();annualden=Counter()
    for doc in target:
        seen=set()
        for s in sentences(doc["text"]):
            for ts in runs(s):
                words=[x[0] for x in ts];unigram.update(words);bigram.update(zip(words,words[1:]))
                denom["target"]+=len(words);srcden["target",doc["source"]]+=len(words);annualden["target",doc["year"]]+=len(words)
            for t,_,_ in grams(s,nlo,nhi):freq[t]+=1;seen.add(t)
        df.update(seen)
    eligible=[t for t in sorted(freq,key=lambda t:(-df[t],-freq[t],t)) if freq[t]>=c["min_freq"] and df[t]>=c["min_docs"]]
    budget=c["max_candidates"]
    if len(eligible)<=budget:selected=eligible
    else:
        # Keep frequent types, high association types and a deterministic exploratory tail.
        # This reduces (but does not eliminate) frequency-only proposal bias.
        def assoc(t):
            ws=t.split()
            return min(math.log2((bigram[x,y]+.5)*(denom["target"]+1)/((unigram[x]+.5)*(unigram[y]+.5))) for x,y in zip(ws,ws[1:]))
        selected=eligible[:int(.6*budget)]
        used=set(selected)
        ranked=sorted((t for t in eligible if t not in used),key=lambda t:(-assoc(t),-df[t],t))
        selected+=ranked[:int(.3*budget)];used=set(selected)
        selected+=sorted((t for t in eligible if t not in used),key=lambda t:ident(c["seed"],w["id"],t))[:budget-len(selected)]
    sel=set(selected);counts=Counter();docs_count=Counter();years=Counter();sources=Counter();context=defaultdict(list);first={}
    # Second pass only stores selected terms. Historical and target rows are sampled by
    # stable hash priorities per term/document; no future documents are scanned.
    for period,ds in (("history",hist),("target",target)):
        for doc in ds:
            seen={}
            for s in sentences(doc["text"]):
                if period=="history":
                    n=sum(len(v) for v in runs(s));denom[period]+=n;srcden[period,doc["source"]]+=n;annualden[period,doc["year"]]+=n
                for t,a,b in grams(s,nlo,nhi):
                    if t not in sel:continue
                    counts[period,t]+=1;years[period,t,doc["year"]]+=1;sources[period,t,doc["source"]]+=1
                    first[t]=min(first.get(t,doc["year"]),doc["year"])
                    # one context per document, deterministic representative
                    if t not in seen:seen[t]=(s,a,b)
            for t,(s,a,b) in seen.items():
                docs_count[period,t]+=1
                cid=ident(w["id"],t)
                rec={"candidate_id":cid,"window":w["id"],"term":t,"period":period,"year":doc["year"],"doc_id":doc["doc_id"],"source":doc["source"],"genre":doc["genre"],"url":doc["url"],"text":s,"start":a,"end":b,"occ_id":ident(cid,doc["doc_id"],s,a,b)}
                priority=int(ident(c["seed"],cid,doc["doc_id"]),16)
                heap=context[period,t];item=(-priority,rec["occ_id"],rec)
                if len(heap)<c["max_contexts_per_period"]:heapq.heappush(heap,item)
                elif item>heap[0]:heapq.heapreplace(heap,item)
    if min(denom.values())<=0:raise ValueError("No lexical units")
    # C-value relative to ALL counted longer target n-grams (not just selected proposals).
    parent_sum=Counter();parent_n=Counter()
    for longer,f in freq.items():
        ws=longer.split()
        subs={" ".join(ws[i:i+n]) for n in range(nlo,len(ws)) for i in range(len(ws)-n+1)}&sel
        for t in subs:parent_sum[t]+=f;parent_n[t]+=1
    out=[];ctx=[];annual=[]
    named_sources=sorted({s for p,s in srcden if p=="target" and s!="unknown"})
    matched=[s for s in named_sources if srcden["history",s]>0]
    for t in selected:
        a=counts["target",t];b=counts["history",t];words=t.split();cid=ident(w["id"],t)
        assert a==freq[t]
        sc=Counter({s:sources["target",t,s] for s in named_sources if sources["target",t,s]>0})
        # Source comparable growth only on named outlets represented in both periods.
        
        matched_growth=float(np.mean([logratio(sources["target",t,s],srcden["target",s],sources["history",t,s],srcden["history",s]) for s in matched])) if matched else np.nan
        pmi=[math.log2((bigram[x,y]+.5)*(denom["target"]+1)/((unigram[x]+.5)*(unigram[y]+.5))) for x,y in zip(words,words[1:])]
        ts=[(bigram[x,y]-(unigram[x]*unigram[y]/denom["target"]))/math.sqrt(max(bigram[x,y],1)) for x,y in zip(words,words[1:])]
        active=sum(years["target",t,y]>0 for y in range(w["start"],w["end"]+1))
        cv=math.log2(len(words))*(a-parent_sum[t]/parent_n[t] if parent_n[t] else a)
        out.append(dict(candidate_id=cid,window=w["id"],term=t,target_start=w["start"],target_end=w["end"],target_freq=a,history_freq=b,target_docs=docs_count["target",t],history_docs=docs_count["history",t],target_units=denom["target"],history_units=denom["history"],target_pm=1e6*a/denom["target"],history_pm=1e6*b/denom["history"],first_observed_year=first[t],length=len(words),boundary_stop=float(words[0] in STOP or words[-1] in STOP),internal_stop=sum(x in STOP for x in words[1:-1]),min_pmi=min(pmi),mean_tscore=float(np.mean(ts)),c_value=cv,source_count=len(sc),source_entropy=entropy(sc),source_max_share=max(sc.values(),default=0)/max(sum(sc.values()),1),source_known_frac=sum(sc.values())/max(a,1),persistence=active/(w["end"]-w["start"]+1),growth_log2=logratio(a,denom["target"],b,denom["history"]),matched_source_growth=matched_growth,matched_sources=len(matched),history_absent=int(b==0)))
        for p in ("history","target"):
            ctx.extend(x[2] for x in sorted(context[p,t],reverse=True))
            for (period,y),d in sorted(annualden.items()):
                if period==p:annual.append(dict(candidate_id=cid,term=t,window=w["id"],period=p,year=y,count=years[p,t,y],corpus_units=d,per_million=1e6*years[p,t,y]/d))
    return out,ctx,annual,dict(window=w["id"],history_docs=len(hist),target_docs=len(target),history_units=denom["history"],target_units=denom["target"],proposals=len(freq),eligible=len(eligible),selected=len(selected),proposal_policy="60% frequency / 30% association / 10% seeded tail when capped",cutoff=w["end"],max_candidates=c["max_candidates"])
