"""Interaction-aware residual repair. Exact joint scoring of valid candidates,
not an exact global T-join solver. Forest proposals are approximate.
"""
import numpy as np
from numba import njit
from quotient import quotient,repair
from scalable import forest_osd
@njit(cache=True)
def localpatterns(h,blocks):
 a=np.zeros(len(blocks),np.int64)
 for b in range(len(blocks)):
  for k in range(4):a[b]|=int(h[blocks[b,k]])<<k
 return a
@njit(cache=True)
def candidate_scores(x,h,blocks,single,lp,cost,moves,pat,used,p):
 # score exact complete block states, and sum of the proposed repair edge prices
 v=0.;a=0.;pa=localpatterns(x,blocks)
 for b in range(len(blocks)):v+=lp[b,pa[b]]-lp[b,pat[b]]
 for q in single:v+=(int(x[q])-int(h[q]))*np.log(p/(1-p))
 for i in range(len(used)):
  if used[i]:a+=cost[i]
 return v,-a
@njit(cache=True)
def run_candidates(h,cost,rel,blocks,single,lp,group,ends,moves,res,m,p,seed):
 pat=localpatterns(h,blocks);nb=len(blocks);P=len(moves);masks=np.array([3,5,9,6,10,12]);comp=np.array([5,4,3,2,1,0]);gap=np.zeros(P);raw=np.zeros(P);gen=np.empty((7,P))
 gen[0]=cost
 for b in range(nb):
  for j in range(6):
   q=6*b+j;z=pat[b];a=masks[j];aa=a^15
   gap[q]=lp[b,z^a]+lp[b,z^aa]-lp[b,z]-lp[b,z^15]
   raw[q]=lp[b,z]-lp[b,z^a]
 for i in range(6*nb,P):raw[i]=abs(np.log((1-p)/p))
 for i in range(P):
  gen[1,i]=max(1e-9,cost[i]+.5*gap[i])
  gen[2,i]=max(1e-9,cost[i]+min(0.,gap[i]))
  gen[3,i]=max(1e-9,raw[i])
  a,b=moves[i];gen[4,i]=rel[a]+(rel[b] if b>=0 else 0.)
  # deterministic pseudo-random perturbation independent of target labels
  u=np.sin((i+1)*12.9898+(seed+1)*78.233)*43758.5453;u-=np.floor(u)
  gen[5,i]=max(1e-9,cost[i]*np.exp((u-.5)*1.5))
  gen[6,i]=max(1e-9,cost[i]*np.exp((.5-u)*1.5))
 best=np.zeros((5,len(h)),np.uint8);val=np.full(5,-1e100);allx=np.zeros((9,len(h)),np.uint8);ex=np.zeros(9);ad=np.zeros(9);co=np.zeros(9);prev=np.zeros(P,np.uint8)
 for j in range(9):
  if j<7:w=gen[j].copy()
  else:
   w=cost.copy()
   for b in range(nb):
    for k in range(6):
     i=6*b+k
     if prev[6*b+comp[k]]:w[i]=max(1e-9,w[i]+gap[i])
  z=forest_osd(np.zeros(P,np.uint8),w,res,ends,m);prev=z.copy();x=h.copy()
  for i in range(P):
   if z[i]:
    x[moves[i,0]]^=1
    if moves[i,1]>=0:x[moves[i,1]]^=1
  allx[j]=x;ex[j],ad[j]=candidate_scores(x,h,blocks,single,lp,cost,moves,pat,z,p)
  pa=localpatterns(x,blocks);gg=np.zeros(group.shape[0]);
  for k in range(len(gg)):
   for b in range(nb):gg[k]+=group[k,b,pa[b]]
   for q in single:gg[k]+=x[q]*np.log(p)+(1-x[q])*np.log(1-p)
  v=np.max(gg);co[j]=v+np.log(np.exp(gg-v).sum())
 # matched proposals: use all exact and additive; interaction proposal only vs random control
 for j in range(9):
  if ex[j]>val[0]:val[0]=ex[j];best[0]=allx[j]
  if ad[j]>val[1]:val[1]=ad[j];best[1]=allx[j]
  if j in (0,3,4,5,6) and ex[j]>val[2]:val[2]=ex[j];best[2]=allx[j]
  if co[j]>val[3]:val[3]=co[j];best[3]=allx[j]
  if j in (0,1,2,7,8) and ex[j]>val[4]:val[4]=ex[j];best[4]=allx[j]
 return best,allx

class InteractionRepair:
 def __init__(self,q,tab,group):self.q=q;self.lp=np.log(np.maximum(tab,1e-15));self.group=group
 def decode(self,s,seed,raw_output=False):
  q=self.q;h,cost,rel=quotient(s,*q.args,self.lp,self.group,q.moves,q.iters,0,q.p);res=(q.c.syndrome(h)^s)[q.keep]
  ans,raw=run_candidates(h,cost,rel,q.args[0],q.args[-1],self.lp,self.group,q.ends,q.moves,res,len(q.keep),q.p,seed)
  for x in ans:assert np.array_equal(q.c.syndrome(x),s)
  return (ans,raw) if raw_output else ans
