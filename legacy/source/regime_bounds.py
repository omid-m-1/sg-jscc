"""Regime-stratified subspace MAP with an exact restricted-decision certificate.
The log mixture MAP on a subgroup is at most logsumexp of per-regime maxima.
Evaluating actual per-regime maximizers gives a lower bound. Bounds are for
MAP in the explored union only, not global ML/coset mass or worst-case LER.
"""
import numpy as np
from numba import njit
from stripe_joint import tables_for_row,apply
from residual_ascent import score

@njit(cache=True)
def maxchain(u):
    k=len(u);v=np.empty((k,2));nxt=np.zeros((k,2),np.int64)
    for a in range(2):v[k-1,a]=u[k-1,a,0]
    for i in range(k-2,-1,-1):
        for a in range(2):
            v0=u[i,a,0]+v[i+1,0];v1=u[i,a,1]+v[i+1,1];nxt[i,a]=int(v1>v0);v[i,a]=max(v0,v1)
    st=np.zeros(k,np.int64);st[0]=int(v[0,1]>v[0,0])
    for i in range(k-1):st[i+1]=nxt[i,st[i]]
    return max(v[0,0],v[0,1]),st

@njit(cache=True)
def two_maxima(pat,lp,ptr,fids,ix,jx,ma,mb,ml,ks,lastf,lastm):
    """Exact maxima for parity 0,1 and two maximizing block patterns."""
    R=len(ks)//2+1;v=np.zeros((R,2));states=np.zeros((R-1,2,np.max(ks)),np.int64)
    for i in range(R-1):
        r=2*i
        for l in range(2):
            z,st=maxchain(tables_for_row(pat,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],l));v[i,l]=z;states[i,l,:ks[r]]=st
    for j in range(len(lastf)):
        f=lastf[j];a=pat[f];v[-1,1]+=lp[f,a^lastm[j]]-lp[f,a]
    base=0.
    for f in range(len(pat)):base+=lp[f,pat[f]]
    best=np.array([0.,-1e100]);trace=np.zeros((R,2),np.int64)
    for i in range(R):
        nxt=np.empty(2)
        for l in range(2):
            a=best[l]+v[i,0];b=best[l^1]+v[i,1];nxt[l]=max(a,b);trace[i,l]=int(b>a)
        best=nxt
    pats=np.empty((2,len(pat)),np.int64)
    for ll in range(2):
        x=pat.copy();l=ll;chosen=np.empty(R,np.int64)
        for i in range(R-1,-1,-1):chosen[i]=trace[i,l];l^=chosen[i]
        for i in range(R-1):apply(x,ptr,fids,ix,jx,ma,mb,ml,2*i,states[i,chosen[i]],chosen[i])
        if chosen[-1]:
            for j in range(len(lastf)):x[lastf[j]]^=lastm[j]
        pats[ll]=x
    return best+base,pats

@njit(cache=True)
def solve(pats,labels,tables,args,last,stratified):
    K=len(tables);lower=np.full(2,-1e100);upper=lower.copy();chosen=np.zeros((2,pats.shape[1]),np.int64)
    pooled=np.zeros_like(tables[0])
    for k in range(K):pooled+=tables[k]/K
    for j in range(len(pats)):
        a=pats[j];l=labels[j];mx=np.empty((K,2));n=K if stratified else 1
        for k in range(n):
            v,x=two_maxima(a,tables[k] if stratified else pooled,*args,*last)
            for q in range(2):
                ll=l^q;z,_=score(x[q],tables)
                if z>lower[ll]:lower[ll]=z;chosen[ll]=x[q]
                mx[k,ll]=v[q]
        if stratified:
            for l in range(2):
                hi=np.max(mx[:,l]);upper[l]=max(upper[l],hi+np.log(np.exp(mx[:,l]-hi).sum()))
    if not stratified:upper[:]=np.inf
    return lower,upper,chosen

class RegimeBounds:
    def __init__(self,uc):self.uc=uc
    def evaluate(self,cand,s,stratified=True):
        u=self.uc;c=u.c;st=u.st;uniq={}
        for x in cand:uniq.setdefault(u.key(x),x)
        xs=list(uniq.values());pats=np.stack([u.pattern(x) for x in xs]);labels=np.array([int(c.logical_label(x)) for x in xs]);lo,hi,pat=solve(pats,labels,u.tables[1:],st.args,st.last,stratified);l=int(lo[1]>lo[0]);cert=bool(lo[l]>hi[l^1]+1e-8)
        for ll in range(2):
            x=((pat[ll,st.fac]&st.bit)!=0).astype(np.uint8);assert np.array_equal(c.syndrome(x),s) and int(c.logical_label(x))==ll
        assert np.all(lo<=hi+1e-6)
        return l,cert,float(max(0,hi[l]-lo[l]))
