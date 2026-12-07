"""Disjoint affine-subspace coset union, with exact local joint factors.
No deployment noise labels or parameter updates. Partial coset mass only.
"""
import numpy as np
from scipy.special import logsumexp
from stripe_joint import conditional_mass,approximate_normalized
from numba import njit
@njit(cache=True)
def allmass(pats,labels,tables,args0,args1):
 out=np.empty((len(pats),len(tables),2))
 for j in range(len(pats)):
  for k in range(len(tables)):
   v=conditional_mass(pats[j],tables[k],*args0,*args1)
   out[j,k,0]=v[labels[j]];out[j,k,1]=v[labels[j]^1]
 return out
class UnionCoset:
 def __init__(self,stripe,group):
  self.st=stripe;c=stripe.c;d=c.d;self.c=c
  self.tables=np.concatenate([stripe.lp[None],np.concatenate([group,np.broadcast_to(stripe.lp[stripe.nb:][None],(len(group),len(stripe.lp)-stripe.nb,16))],axis=1)])
  self.pivot=np.arange(c.n);ln=np.zeros(c.n,np.uint8);self.inds=[];self.masks=[]
  for z in c.zchecks:
   r=min(z)//d
   if r%2:continue
   self.pivot[list(z)]=z[0]
  for r in range(0,d-1,2):
   ids=np.arange(r*d,(r+2)*d);l=(ids<(r+1)*d).astype(np.uint8);l^=(self.pivot[ids]<(r+1)*d).astype(np.uint8);a=ids[l>0];assert len(a);self.inds.append(a[0]);self.masks.append(a)
  self.pivot[(d-1)*d:]= (d-1)*d
 def key(self,x):
  z=x^x[self.pivot]
  for i,a in zip(self.inds,self.masks):
   if z[i]:z[a]^=1
  return np.packbits(z).tobytes()
 def pattern(self,x):
  st=self.st;pat=np.zeros(st.N,np.int64);np.bitwise_xor.at(pat,st.fac,st.bit*x.astype(np.int64));return pat
 def select(self,candidates,anchor):
  uniq={}
  for x in candidates:uniq.setdefault(self.key(x),x)
  xx=list(uniq.values());pats=np.stack([self.pattern(x) for x in xx]);labels=np.array([int(self.c.logical_label(x)) for x in xx]);a=self.pattern(anchor)
  m=allmass(pats,labels,self.tables,self.st.args,self.st.last);at=np.stack([approximate_normalized(t,a,self.st.nb) for t in self.tables]);am=allmass(pats,labels,at,self.st.args,self.st.last)
  # same exact hypothesis support for all variants; uniform source prior.
  # mixture over full configurations versus independent per-block mixture.
  v=np.array([logsumexp(m[:,0,:],axis=0),logsumexp(am[:,0,:],axis=0),logsumexp(m[:,1:,:],axis=(0,1)),logsumexp(am[:,1:,:],axis=(0,1)),np.max(logsumexp(m[:,1:,:],axis=1),axis=0)])
  return np.argmax(v,axis=1),len(xx)

from stripe_joint import conditional_mass_map
@njit(cache=True)
def allmass_map(pats,labels,tables,args0,args1):
 out=np.empty((len(pats),len(tables),2));maps=out.copy()
 for j in range(len(pats)):
  for k in range(len(tables)):
   v,b=conditional_mass_map(pats[j],tables[k],*args0,*args1)
   out[j,k,0]=v[labels[j]];out[j,k,1]=v[labels[j]^1];maps[j,k,0]=b[labels[j]];maps[j,k,1]=b[labels[j]^1]
 return out,maps

def matched_controls(self,candidates,anchor):
 uniq={};points={}
 for x in candidates:uniq.setdefault(self.key(x),x);points.setdefault(np.packbits(x).tobytes(),x)
 xx=list(uniq.values());pats=np.stack([self.pattern(x) for x in xx]);labels=np.array([int(self.c.logical_label(x)) for x in xx]);a=self.pattern(anchor)
 m,mp=allmass_map(pats,labels,self.tables,self.st.args,self.st.last);at=np.stack([approximate_normalized(t,a,self.st.nb) for t in self.tables]);am=allmass(pats,labels,at,self.st.args,self.st.last)
 point=np.full((len(points),2),-1e100)
 for i,x in enumerate(points.values()):
  pat=self.pattern(x);pr=np.sum(self.tables[1:,np.arange(len(pat)),pat],axis=1);point[i,int(self.c.logical_label(x))]=logsumexp(pr)
 v=np.array([logsumexp(m[:,0,:],axis=0),logsumexp(am[:,0,:],axis=0),logsumexp(m[:,1:,:],axis=(0,1)),logsumexp(am[:,1:,:],axis=(0,1)),np.max(logsumexp(m[:,1:,:],axis=1),axis=0),np.max(point,axis=0),logsumexp(point,axis=0),logsumexp(np.max(mp[:,1:,:],axis=0),axis=0)])
 return np.argmax(v,axis=1),len(xx)
UnionCoset.matched=matched_controls

def correction_for_label(c,candidates,label,syndrome):
 """Any representative of the selected logical class is a valid recovery."""
 x=next((x.copy() for x in candidates if int(c.logical_label(x))==int(label)),None)
 if x is None:
  x=candidates[0].copy();x[c.logical_z]^=1
 assert int(c.logical_label(x))==int(label)
 assert np.array_equal(c.syndrome(x),syndrome)
 return x
