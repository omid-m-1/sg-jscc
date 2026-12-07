"""Boundary-coupled nested subgroup contraction for the inherited rotated code.
Windows partition physical rows. All Z checks internal to a window, plus a
single full logical row in each window, generate independent binary variables.
Exact sum within a window via bounded-width transfer DP. The canonical key
quotients out precisely these generators, so candidate subspaces are disjoint.
"""
import numpy as np
from numba import njit
from scipy.special import logsumexp

@njit(cache=True)
def canonical(x,ptr,qubits):
    y=x.copy()
    for j in range(len(ptr)-1):
        a=ptr[j];b=ptr[j+1]
        if y[qubits[a]]:
            for i in range(a,b):y[qubits[i]]^=1
    return y

@njit(cache=True)
def window_mass(pat,lp,fs,ptr,offs,lmask,constant,start,end,states,span,logical):
    # Probability-domain forward recursion, rescaled at every step.
    v=np.zeros(states);v[0]=1.;mask=states-1;half=states//2
    logz=0.
    for j in constant:
        f=fs[j];logz+=lp[f,pat[f]^(lmask[j] if logical else 0)]
    for t in range(start,end):
        a=ptr[t];b=ptr[t+1];nxt=np.zeros(states)
        for q in range(states):
            # q records the most recent span variables, newest in bit 0.
            z=v[q>>1]+v[(q>>1)+half]
            if z==0.:continue
            l=0.
            for j in range(a,b):
                f=fs[j];l+=lp[f,pat[f]^offs[j,q]^(lmask[j] if logical else 0)]
            nxt[q]=z*np.exp(l)
        norm=nxt.sum()
        if norm<=0.:return -1e100
        v=nxt/norm;logz+=np.log(norm)
    return logz

@njit(cache=True)
def masses(pat,lp,fs,ptr,offs,lmask,const_ptr,const_ids,win_ptr,states,span):
    mass=np.array([0.,-1e100])
    for i in range(len(win_ptr)-1):
        cs=const_ids[const_ptr[i]:const_ptr[i+1]]
        a=window_mass(pat,lp,fs,ptr,offs,lmask,cs,win_ptr[i],win_ptr[i+1],states,span,0)
        b=window_mass(pat,lp,fs,ptr,offs,lmask,cs,win_ptr[i],win_ptr[i+1],states,span,1)
        u=np.logaddexp(mass[0]+a,mass[1]+b);v=np.logaddexp(mass[1]+a,mass[0]+b)
        mass[0]=u;mass[1]=v
    return mass

@njit(cache=True)
def all_masses(pats,labels,tables,args):
    m=np.full((len(pats),len(tables),2),-1e100)
    for j in range(len(pats)):
        for k in range(len(tables)):
            v=masses(pats[j],tables[k],*args)
            m[j,k,labels[j]]=v[0];m[j,k,labels[j]^1]=v[1]
    return m

class NestedStrips:
    def __init__(self,uc,width=4):
        assert width>=2 and width%2==0
        c=uc.c;st=uc.st;d=c.d;self.uc=uc;self.width=width
        # Fixed-width windows have aligned boundaries, never splitting a source block.
        windows=[(r,min(r+width,d)) for r in range(0,d,width)]
        checkrows=[[] for _ in range(d-1)]
        for z in c.zchecks:checkrows[min(z)//d].append(tuple(sorted(z)))
        order=[];piv=[];cp=[0];wptr=[0];factor_info=[];maxspan=1
        # Map factor IDs to their physical support in one pass.
        supports=[[] for _ in range(st.N)]
        for q,f in enumerate(st.fac):supports[int(f)].append(q)
        facrows=[[] for _ in range(d)]
        for f,s in enumerate(supports):facrows[min(s)//d].append(f)
        for wi,(lo,hi) in enumerate(windows):
            zs=[z for r in range(lo,hi-1) for z in checkrows[r]]
            # Canonical triangular basis: top row pivot, then final logical row.
            for z in sorted(zs,key=lambda z:(z[0]//d,z[0]%d)):
                piv.extend(z);cp.append(len(piv))
            piv.extend(range((hi-1)*d,hi*d));cp.append(len(piv))
            # Transfer DP order: column-major to bound the frontier width.
            zs.sort(key=lambda z:(z[0]%d,z[0]//d));base=len(order);order.extend(zs)
            byq={}
            for i,z in enumerate(zs):
                for q in z:byq.setdefault(q,[]).append(base+i)
            wptr.append(len(order))
            for row in range(lo,hi):
                for f in facrows[row]:
                    support=supports[f];assert max(support)//d<hi
                    masks={};lm=0
                    for q in support:
                        if q//d==hi-1:lm^=int(st.bit[q])
                        for i in byq.get(q,[]):masks[i]=masks.get(i,0)^int(st.bit[q])
                    last=max(masks,default=-1)
                    if masks:maxspan=max(maxspan,last-min(masks)+1)
                    factor_info.append((wi,last,f,lm,masks))
        # Every Z generator plus one row per window is independent. Every basis
        # generator preserves syndrome; each row flips logical parity exactly once.
        assert maxspan<=width+1,(width,maxspan)
        S=1<<maxspan
        # All active factors in buckets by last variable; constants at the end.
        buckets=[[] for _ in order];const=[[] for _ in windows]
        for wi,last,f,lm,m in factor_info:
            (const[wi] if last<0 else buckets[last]).append((last,f,lm,m))
        fs=[];offset=[];lms=[];ptr=[0];cptr=[0];cids=[]
        def append(v):
            last,f,lm,m=v;fs.append(f);lms.append(lm);off=np.zeros(S,np.uint8)
            for i,mask in m.items():off^=(((np.arange(S)>>(last-i))&1)*mask).astype(np.uint8)
            offset.append(off)
        for b in buckets:
            for v in b:append(v)
            ptr.append(len(fs))
        for b in const:
            for v in b:cids.append(len(fs));append(v)
            cptr.append(len(cids))
        assert sorted(fs)==list(range(st.N))
        self.cp=np.array(cp,np.int64);self.piv=np.array(piv,np.int64)
        self.args=(np.array(fs,np.int64),np.array(ptr,np.int64),np.array(offset,np.uint8),np.array(lms,np.uint8),np.array(cptr,np.int64),np.array(cids,np.int64),np.array(wptr,np.int64),S,maxspan)
    def evaluate(self,candidates):
        c=self.uc.c;uniq={}
        for x in candidates:
            key=np.packbits(canonical(x,self.cp,self.piv)).tobytes();uniq.setdefault(key,x)
        xs=list(uniq.values());pats=np.stack([self.uc.pattern(x) for x in xs]);labels=np.array([int(c.logical_label(x)) for x in xs])
        m=all_masses(pats,labels,self.uc.tables[1:],self.args)
        v=logsumexp(m,axis=(0,1));return int(v[1]>v[0]),v,len(xs)
