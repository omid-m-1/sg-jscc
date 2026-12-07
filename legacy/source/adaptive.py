"""Source-only adaptive parity-region construction and region max-product BP.
No target labels are used to select regions. The final syndrome repair is graph OSD0.
"""
import numpy as np
from numba import njit
from scipy.special import logsumexp
from local import laws,W
from surface import SurfaceCode
from scalable import FastBP,forest_osd,root
from itertools import product


def source_components(c,p,r,family='sparse'):
    pairs,rates,*_=laws(p,r,family)
    d=c.d
    tiles=[np.array([0,1,3,4])] if d==3 else [np.array([(i+a)*d+j+b for a in range(W) for b in range(W)]) for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)]
    localids=[0,1,4,5] if d==3 else list(range(16))
    parent=np.arange(c.n); allpairs=[]; pairrates=[]; single=np.full((4,c.n),p)
    for t in tiles:
        mp=dict(zip(localids,t));single[:,t]=rates[:,localids]
        for z,(u,v) in enumerate(pairs):
            if u in mp and v in mp and np.any(rates[:,16+z]>0):
                a,b=int(mp[u]),int(mp[v]); parent[root(parent,a)]=root(parent,b);allpairs.append((a,b));pairrates.append(rates[:,16+z])
    blocks,tables,fid=components_from_faults(c.n,single,allpairs,pairrates)
    return blocks,tables,fid,allpairs,np.asarray(pairrates),single


def components_from_faults(n,single,allpairs,pairrates,max_component_bits=8):
    """Generic source bank: single has shape (K,n), pairrates (E,K).
    Each configuration specifies independent Bernoulli fault events.
    Cross-component dependence from a shared hidden configuration is approximated.
    This prototype explicitly rejects oversized components instead of silently
    allocating exponential tables; cutting such components is future work.
    """
    single=np.asarray(single);pairrates=np.asarray(pairrates);K=single.shape[0]
    assert single.shape[1]==n and len(allpairs)==len(pairrates)
    parent=np.arange(n)
    for a,b in allpairs:parent[root(parent,a)]=root(parent,b)
    groups={}
    for i in range(n):groups.setdefault(int(root(parent,i)),[]).append(i)
    blocks=[tuple(v) for v in groups.values()];fid=np.empty(n,int);bits=np.empty(n,int)
    if max(map(len,blocks))>max_component_bits:raise ValueError("oversized source correlation component; bounded partitioning is not implemented")
    for j,b in enumerate(blocks):fid[list(b)]=j;bits[list(b)]=1<<np.arange(len(b))
    edges=[[] for _ in blocks]
    for (a,b),rr in zip(allpairs,pairrates):edges[fid[a]].append((bits[a]^bits[b],rr))
    tables=[]; cache={}
    for i,b in enumerate(blocks):
        sb=single[:,b];key=(sb.tobytes(),tuple((int(mask),rr.tobytes()) for mask,rr in edges[i]))
        if key not in cache:
            ix=np.arange(1<<len(b));z=np.zeros((K,len(ix)));z[:,0]=1
            for j,rr in enumerate(sb.T):z=(1-rr[:,None])*z+rr[:,None]*z[:,ix^(1<<j)]
            for mask,rr in edges[i]:z=(1-rr[:,None])*z+rr[:,None]*z[:,ix^mask]
            cache[key]=z.mean(0)
        tables.append(cache[key])
    return blocks,tables,fid


def plan_regions(c,components,tables,fid,max_bits=8,policy='adaptive',budget=2.0):
    # Enumerate every check, not hand-picked plaquettes. A candidate is the
    # smallest union of physical correlation components covering the check.
    # Each candidate can absorb every stabilizer wholly contained in it.
    C={};keys=[]
    for j,qs in enumerate(c.xchecks):
        key=tuple(sorted(set(fid[list(qs)])));keys.append(key)
        if sum(len(components[i]) for i in key)<=max_bits:C.setdefault(key,[]).append(j)
    # Discover subset checks using the checks incident on candidate qubits.
    # Compute exact expected local MAP success with/without absorbed parity.
    options=[];cache={}
    for key in C:
        if policy=='component' and len(key)>1:continue
        vs=tuple(q for i in key for q in components[i]);mp={q:1<<j for j,q in enumerate(vs)};qset=set(vs)
        checkids=sorted({int(j) for q in vs for j in c.column_checks[q] if set(c.xchecks[j])<=qset})
        masks=tuple(sum(mp[q] for q in c.xchecks[j]) for j in checkids)
        if not masks:continue
        sig=(tuple(tables[i].tobytes() for i in key),masks)
        if sig not in cache:
            pr=np.ones(1)
            for i in key:pr=np.kron(tables[i],pr)
            idx=np.arange(len(pr));par=np.array([x.bit_count()%2 for x in range(len(pr))]);ss=sum((par[idx&m]<<j) for j,m in enumerate(masks));m=np.zeros(1<<len(masks));np.maximum.at(m,ss,pr)
            # improvement in exact block MAP success, penalize extra state work
            # Incremental expected MAP gain over the best separate components
            # with their own internal checks already observed. This prevents
            # greedy selection from consuming every component before merges.
            sep=1.
            for i in key:
                b=components[i];loc={q:1<<j for j,q in enumerate(b)};bset=set(b)
                internal=sorted({int(j) for q in b for j in c.column_checks[q] if set(c.xchecks[j])<=bset})
                bi=np.arange(len(tables[i])); bp=np.array([x.bit_count()%2 for x in range(len(bi))]);si=np.zeros(len(bi),int)
                for j,k in enumerate(internal):si|=bp[bi&sum(loc[q] for q in c.xchecks[k])]<<j
                sm=np.zeros(1<<len(internal));np.maximum.at(sm,si,tables[i]);sep*=sm.sum()
            gain=float(m.sum()-(sep if len(key)>1 else pr.max()));work=len(pr)*len(vs);base=sum(len(tables[i])*len(components[i]) for i in key)
            cache[sig]=(pr,gain,work,base)
        pr,gain,work,base=cache[sig]
        options.append((gain/max(1,work-base+base*.1),key,vs,checkids,pr,gain,work-base))
    if callable(policy):
        options=[a for a in options if policy(a,components,c)>-1e90]
        options.sort(key=lambda a:(-policy(a,components,c),a[1]))
    if policy=='none':options=[]
    if policy=='random':np.random.default_rng(52).shuffle(options)
    elif not callable(policy):options.sort(key=lambda a:(len(a[1])==1,-a[0],a[1]))
    left=budget*sum(len(t)*len(b) for b,t in zip(components,tables));used=set();out=[];selected=[];pri=[]
    for _,key,vs,cs,pr,gain,extra in options:
        if used.intersection(key) or extra>left or gain<=1e-12:continue
        used.update(key);left-=max(0,extra);out.append(vs);selected.append(cs);pri.append(pr)
    for j,b in enumerate(components):
        if j not in used:out.append(b);selected.append([]);pri.append(tables[j])
    return out,selected,pri

@njit(cache=True)
def parity(x):
    p=0
    while x:p^=1;x&=x-1
    return p

@njit(cache=True)
def region_bp(s,bs,bv,ps,lp,lockptr,lockids,lockmasks,regptr,regedges,edge_masks,checkptr,checkedges,iters,mode):
    n=len(bv);E=len(edge_masks);msg=np.zeros(E);out=np.zeros(E);bestpat=np.zeros(len(bs)-1,np.int64);rel=np.zeros(n);hard=np.zeros(n,np.uint8)
    # local bit reliability and region state search after final incoming messages
    for it in range(iters+1):
        for b in range(len(bs)-1):
            start=regptr[b];stop=regptr[b+1];deg=stop-start
            mm=np.full((deg,2),-1e100);bm=np.full((bs[b+1]-bs[b],2),-1e100);best=-1e100;pat=0
            for a in range(ps[b+1]-ps[b]):
                good=True
                for z in range(lockptr[b],lockptr[b+1]):
                    if parity(a&lockmasks[z])!=s[lockids[z]]:good=False;break
                if not good:continue
                v=lp[ps[b]+a]
                for z in range(start,stop):
                    e=regedges[z];v-=parity(a&edge_masks[e])*msg[e]
                if v>best:best=v;pat=a
                if it==iters:
                    for j in range(len(bm)):
                        k=(a>>j)&1;bm[j,k]=max(bm[j,k],v)
                else:
                    for z in range(start,stop):
                        e=regedges[z];k=parity(a&edge_masks[e]);u=v+k*msg[e]
                        if mode==0:mm[z-start,k]=max(mm[z-start,k],u)
                        else:mm[z-start,k]=np.logaddexp(mm[z-start,k],u)
            if it==iters:
                for j in range(len(bm)):
                    q=bv[bs[b]+j];hard[q]=(pat>>j)&1;rel[q]=min(100.,abs(bm[j,0]-bm[j,1]))
            else:
                for z in range(start,stop):out[regedges[z]]=min(100.,max(-100.,mm[z-start,0]-mm[z-start,1]))
        if it==iters:break
        for c in range(len(checkptr)-1):
            for z in range(checkptr[c],checkptr[c+1]):
                e=checkedges[z];sg=-1. if s[c] else 1.;mn=100.
                for w in range(checkptr[c],checkptr[c+1]):
                    if w==z:continue
                    v=out[checkedges[w]];sg*=(-1. if v<0 else 1.);mn=min(mn,abs(v))
                msg[e]=.35*msg[e]+.65*.85*sg*mn
    return hard,rel

class Adaptive:
    def __init__(self,c,components,tables,fid,p,max_bits=8,policy='adaptive',budget=2.,iters=12,mode=0):
        self.c=c;self.iters=iters;self.mode=mode;self.blocks,self.locks,pri=plan_regions(c,components,tables,fid,max_bits,policy,budget)
        self.stats={'regions':len(self.blocks),'absorbed_checks':sum(map(len,self.locks)),'max_bits':max(map(len,self.blocks)),'state_work':sum(len(b)*len(t) for b,t in zip(self.blocks,pri))}
        bs=np.r_[0,np.cumsum([len(b) for b in self.blocks])];bv=np.concatenate(self.blocks);ps=np.r_[0,np.cumsum(list(map(len,pri)))];lp=np.log(np.maximum(np.concatenate(pri),1e-15));fac=np.empty(c.n,int);bit=np.empty(c.n,int)
        for i,b in enumerate(self.blocks):fac[list(b)]=i;bit[list(b)]=1<<np.arange(len(b))
        lptr=[0];li=[];lm=[];removed=set()
        for cs in self.locks:
            for j in cs:li.append(j);lm.append(sum(bit[q] for q in c.xchecks[j]));removed.add(j)
            lptr.append(len(li))
        cp=[0];edge_masks=[];regs=[[] for _ in self.blocks]
        for j,qs in enumerate(c.xchecks):
            if j not in removed:
                masks={}
                for q in qs:masks[fac[q]]=masks.get(fac[q],0)^bit[q]
                for f,m in masks.items():regs[f].append(len(edge_masks));edge_masks.append(m)
            cp.append(len(edge_masks))
        rp=np.r_[0,np.cumsum(list(map(len,regs)))];re=np.array([i for a in regs for i in a],int)
        self.args=(bs,bv,ps,lp,np.asarray(lptr),np.asarray(li,dtype=int),np.asarray(lm,dtype=int),rp,re,np.asarray(edge_masks,dtype=int),np.asarray(cp),np.arange(len(edge_masks)))
        self.ends=FastBP(c,np.full(c.n,p),iters).ends
    def decode(self,s):
        h,rel=region_bp(s,*self.args,self.iters,self.mode)
        if not np.array_equal(self.c.syndrome(h),s):h=forest_osd(h,rel,s,self.ends,self.c.m)
        assert np.array_equal(self.c.syndrome(h),s)
        return h
