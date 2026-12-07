"""Independent sum-product OSD0 and graphlike fault matching controls."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import networkx as nx
from numba import njit
from bp_osd import BP_OSD0
from scalable import forest_osd
from mechanism_bp import MechanismCode
try:import pymatching
except ImportError:pymatching=None
@njit(cache=True)
def sumproduct(n,m,ev,cp,ce,vp,ve,s,llr,iters):
 E=len(ev);msg=np.zeros(E);q=llr[ev].copy();post=llr.copy();h=np.zeros(n,np.uint8)
 for step in range(iters):
  nxt=np.zeros(E)
  for a in range(m):
   for j in range(cp[a],cp[a+1]):
    i=ce[j];u=-1. if s[a] else 1.
    for k in range(cp[a],cp[a+1]):
     if j!=k:u*=np.tanh(.5*q[ce[k]])
    u=max(-1.+1e-12,min(1.-1e-12,u));nxt[i]=2*np.arctanh(u)
  msg=.35*msg+.65*nxt
  for i in range(n):
   z=llr[i]
   for j in range(vp[i],vp[i+1]):z+=msg[ve[j]]
   post[i]=z;h[i]=z<0
  ok=True
  for a in range(m):
   z=0
   for j in range(cp[a],cp[a+1]):z^=h[ev[ce[j]]]
   if z!=s[a]:ok=False;break
  if ok:return h,post,True
  for i in range(E):q[i]=post[ev[i]]-msg[i]
 return h,post,False
class SumBP:
 def __init__(self,c,probs,iters=12):
  self.c=c;self.b=BP_OSD0(c,iterations=iters,build_columns=False);self.llr=np.log((1-probs)/probs);self.ends=np.full((c.n,2),c.m,int)
  for i,cc in enumerate(c.column_checks):
   assert len(cc)<=2;self.ends[i,:len(cc)]=cc
 def beliefs(self,s):
  b=self.b;return sumproduct(b.n,b.m,b.evar,b.cp,b.ce,b.vp,b.ve,s,self.llr,b.iterations)
 def decode(self,s):
  h,l,ok=self.beliefs(s)
  if not ok:h=forest_osd(h,l,s,self.ends,self.c.m)
  assert np.array_equal(self.c.syndrome(h),s);return h
class GraphMatching:
 def __init__(self,c):
  self.c=c;self.ends=np.full((c.n,2),c.m,int);self.edge_groups={}
  for i,cc in enumerate(c.column_checks):
   if len(cc)>2:raise ValueError('non-graphlike fault')
   self.ends[i,:len(cc)]=cc
   if len(cc):self.edge_groups.setdefault(tuple(sorted(self.ends[i])),[]).append(i)
 def decode(self,s,weights):
  neg=(weights<0).astype(np.uint8);ss=s^self.c.syndrome(neg);w=np.abs(weights)+1e-9
  choices=[min(v,key=lambda i:w[i]) for v in self.edge_groups.values()];chosen=dict(zip(self.edge_groups,choices));z=np.zeros(self.c.n,np.uint8)
  if pymatching is not None:
   m=pymatching.Matching()
   for (a,b),i in chosen.items():
    if b==self.c.m:m.add_boundary_edge(a,fault_ids=i,weight=float(w[i]))
    else:m.add_edge(a,b,fault_ids=i,weight=float(w[i]))
   out=m.decode(ss);z[:len(out)]=out
  else:
   if self.c.m>200:raise RuntimeError('PyMatching unavailable; exact NetworkX fallback restricted to <=200 checks')
   defects=np.flatnonzero(ss);nd=len(defects)
   if nd:
    edges=np.array(list(chosen));a,b=edges.T;v=w[np.array(choices)];G=csr_matrix((np.r_[v,v],(np.r_[a,b],np.r_[b,a])),shape=(self.c.m+1,self.c.m+1));D,pre=dijkstra(G,directed=False,indices=defects,return_predecessors=True);bd=D[:,self.c.m];dd=D[:,defects];gain=bd[:,None]+bd[None,:]-dd
    ii,jj=np.where(np.triu(gain,1)>1e-10);g=nx.Graph();g.add_nodes_from(range(nd));g.add_weighted_edges_from((int(i),int(j),float(gain[i,j])) for i,j in zip(ii,jj));pairs=nx.max_weight_matching(g);used={u for ab in pairs for u in ab}
    for i,j in [(i,int(defects[j])) for i,j in pairs]+[(i,self.c.m) for i in range(nd) if i not in used]:
     a=int(defects[i]);b=j
     while b!=a:
      t=int(pre[i,b]);z[chosen[tuple(sorted((t,b)))]]^=1;b=t
  z^=neg;assert np.array_equal(self.c.syndrome(z),s);return z
class FaultMatching:
 def __init__(self,c,pairs,pairrates,singles,iters=12):
  self.ext=MechanismCode(c,pairs);self.c=c;self.prob=np.clip(np.r_[singles.mean(0),pairrates.mean(1)],1e-10,1-1e-10);self.w=np.log((1-self.prob)/self.prob);self.bp=SumBP(self.ext,self.prob,iters);self.g=GraphMatching(self.ext)
 def decode(self,s,belief=False):
  w=self.bp.beliefs(s)[1] if belief else self.w
  z=self.ext.physical(self.g.decode(s,w));assert np.array_equal(self.c.syndrome(z),s);return z
