"""Independent-rate min-sum BP with exact GF(2) OSD-order-0 fallback.

This is an independent implementation, not the third-party LDPC BP+OSD library.
OSD-order-0 here re-solves syndrome using least-reliable independent columns.
"""
import numpy as np
from itertools import chain
from numba import njit
from bb_physics import PivotBasis,packed,unpack

@njit(cache=True)
def bp_llr(n,m,edge_check,edge_var,check_ptr,check_edge,var_ptr,var_edge,syn,llr0,iters,damp):
 E=len(edge_check)
 q=np.empty(E,np.float64);rr=np.zeros(E,np.float64)
 for e in range(E):q[e]=llr0[edge_var[e]]
 post=np.empty(n,np.float64)
 hard=np.zeros(n,np.uint8)
 for step in range(iters):
  newrr=np.zeros(E,np.float64)
  for a in range(m):
   start=check_ptr[a];end=check_ptr[a+1]
   for j in range(start,end):
    ei=check_edge[j]
    sign=-1.0 if syn[a] else 1.0
    mn=1e8
    for kk in range(start,end):
     ej=check_edge[kk]
     if ej==ei:continue
     z=q[ej]
     if z<0:sign=-sign
     if abs(z)<mn:mn=abs(z)
    newrr[ei]=sign*mn*.78
  for e in range(E):rr[e]=damp*rr[e]+(1-damp)*newrr[e]
  for i in range(n):
   z=llr0[i]
   for j in range(var_ptr[i],var_ptr[i+1]):z+=rr[var_edge[j]]
   post[i]=z
   hard[i]=1 if z<0 else 0
  ok=True
  for a in range(m):
   parity=0
   for j in range(check_ptr[a],check_ptr[a+1]):parity^=hard[edge_var[check_edge[j]]]
   if parity != syn[a]:ok=False;break
  if ok:return hard,post,True,step+1
  for e in range(E):q[e]=post[edge_var[e]]-rr[e]
 return hard,post,False,iters

class BP_OSD0:
 def __init__(self,code,p=.055,iterations=24,build_columns=True):
  self.code=code;self.n=code.n;self.m=code.m;self.p=p;self.iterations=iterations
  echeck=[];evar=[];cedge=[[] for _ in range(self.m)];vedge=[[] for _ in range(self.n)]
  for a in range(self.m):
   for i in code.check_vars[a]:
    e=len(echeck);echeck.append(a);evar.append(i)
    cedge[a].append(e);vedge[i].append(e)
  self.echeck=np.array(echeck,np.int32);self.evar=np.array(evar,np.int32)
  self.cp=np.array([0]+list(np.cumsum([len(x) for x in cedge])),np.int32)
  self.ce=np.array(list(chain.from_iterable(cedge)),np.int32)
  self.vp=np.array([0]+list(np.cumsum([len(x) for x in vedge])),np.int32)
  self.ve=np.array(list(chain.from_iterable(vedge)),np.int32)
  self.column=[sum(1<<int(a) for a in code.column_checks[i]) for i in range(self.n)] if build_columns else None
  self.prior=np.full(self.n,np.log((1-p)/p),float)

 def decode(self,syndrome,prior_llr=None):
  s=np.asarray(syndrome,dtype=np.uint8)
  l=self.prior if prior_llr is None else np.asarray(prior_llr,float)
  hard,post,converged,it=bp_llr(self.n,self.m,self.echeck,self.evar,self.cp,self.ce,self.vp,self.ve,s,l,self.iterations,.35)
  if converged:
   return hard,post,{'bp_converged':True,'bp_iterations':it,'osd':False}
  basis=PivotBasis()
  for col in np.argsort(abs(post)):
   basis.add(self.column[int(col)],1<<int(col))
   if len(basis.piv)==self.m:break
  # full-rank syndrome constraints for rotated surface codes
  residual=s^self.code.syndrome(hard)
  rr,tag=basis.reduce(packed(residual))
  if rr:raise RuntimeError('OSD0 failed to span syndrome; inconsistent parity check')
  candidate=hard^unpack(tag,self.n)
  if not np.array_equal(self.code.syndrome(candidate),s):raise AssertionError('invalid post-OSD syndrome')
  return candidate,post,{'bp_converged':False,'bp_iterations':it,'osd':True}
