"""Non-additive syndrome-preserving MAP refinement. Fixed logical class.
Exact conditional strip moves, mixture-likelihood minorization, no coset sum."""
import numpy as np
from numba import njit
from stripe_joint import tables_for_row,chain,apply,approximate_normalized
@njit(cache=True)
def score(pat,tables):
 a=np.zeros(len(tables))
 for k in range(len(tables)):
  for f in range(len(pat)):a[k]+=tables[k,f,pat[f]]
 z=np.max(a);w=np.exp(a-z);return z+np.log(w.sum()),w/w.sum()
@njit(cache=True)
def exchange(pat,lp,ptr,fids,ix,jx,ma,mb,ml,ks,lastf,lastm):
 R=len(ks)//2+1;v=np.zeros((R,2));states=np.zeros((R-1,2,np.max(ks)),np.int64)
 for i in range(R-1):
  r=2*i
  for l in range(2):
   val,_,st=chain(tables_for_row(pat,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],l));v[i,l]=val;states[i,l,:ks[r]]=st
 for j in range(len(lastf)):
  f=lastf[j];a=pat[f];v[-1,1]+=lp[f,a^lastm[j]]-lp[f,a]
 best=np.array([0.,-1e100]);trace=np.zeros((R,2),np.int64)
 for i in range(R):
  nxt=np.empty(2)
  for l in range(2):
   a=best[l]+v[i,0];b=best[l^1]+v[i,1];nxt[l]=max(a,b);trace[i,l]=int(b>a)
  best=nxt
 if best[0]<=1e-10:return pat
 l=0;chosen=np.empty(R,np.int64)
 for i in range(R-1,-1,-1):chosen[i]=trace[i,l];l^=chosen[i]
 for i in range(R-1):apply(pat,ptr,fids,ix,jx,ma,mb,ml,2*i,states[i,chosen[i]],chosen[i])
 if chosen[-1]:
  for j in range(len(lastf)):pat[lastf[j]]^=lastm[j]
 return pat
@njit(cache=True)
def optimize(pat,tables,args,last,sweeps,exchange_on):
 old,w=score(pat,tables);initial=old;ptr,fids,ix,jx,ma,mb,ml,ks=args
 for it in range(sweeps):
  lp=np.zeros_like(tables[0])
  for k in range(len(w)):lp+=w[k]*tables[k]
  if exchange_on:pat=exchange(pat,lp,*args,*last)
  for j in range(len(ks)):
   r=j if it%2==0 else len(ks)-1-j
   v,_,st=chain(tables_for_row(pat,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],0))
   if v>1e-10:apply(pat,ptr,fids,ix,jx,ma,mb,ml,r,st,0)
  new,w=score(pat,tables)
  if new<old-1e-7:raise ValueError('monotonicity violation')
  if new<=old+1e-8:break
  old=new
 return pat,old,old-initial
class ResidualAscent:
 def __init__(self,uc,sweeps=3):self.uc=uc;self.st=uc.st;self.c=uc.c;self.sweeps=sweeps
 def run(self,candidates,anchor,s):
  c=self.c;st=self.st;group=self.uc.tables[1:];a=self.uc.pattern(anchor)
  additive=np.stack([approximate_normalized(t,a,st.nb) for t in group]);pts=[x.copy() for x in candidates]
  if len({int(c.logical_label(x)) for x in pts})<2:
   for x in list(pts):
    y=x.copy();y[c.logical_z]^=1;pts.append(y)
  pats=np.stack([self.uc.pattern(x) for x in pts]);labels=np.array([int(c.logical_label(x)) for x in pts]);out={};gains={}
  for name,tables,ex,steps in [('Augmented point MAP',group,False,0),('Joint stabilizer ascent',group,False,self.sweeps),('Joint parity exchange ascent',group,True,self.sweeps),('Additive parity exchange ascent',additive,True,self.sweeps)]:
   v=[];gg=[]
   for l in range(2):
    ids=np.flatnonzero(labels==l);j=max(ids,key=lambda i:score(pats[i],tables)[0]);pat,sc,g=optimize(pats[j].copy(),tables,st.args,st.last,steps,ex)
    x=((pat[st.fac]&st.bit)!=0).astype(np.uint8)
    assert np.array_equal(c.syndrome(x),s) and int(c.logical_label(x))==l
    v.append(sc);gg.append(g)
   out[name]=int(v[1]>v[0]);gains[name]=gg
  return out,gains
