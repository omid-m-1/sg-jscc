"""Rotated planar [[d^2,1,d]] CSS code. All stabilizers and logicals derived from geometry."""
import numpy as np
from dataclasses import dataclass
from bb_physics import gf_rank, PivotBasis, packed, unpack

@dataclass
class SurfaceCode:
 d:int
 def __post_init__(self):
  d=self.d; self.n=d*d
  if d<3 or d%2!=1:raise ValueError('odd d>=3')
  x=[];z=[]
  for r in range(d-1):
   for c in range(d-1):
    a=(r*d+c,r*d+c+1,(r+1)*d+c,(r+1)*d+c+1)
    (x if (r+c)%2==0 else z).append(a)
  for c in range(d-1):
   a=(c,c+1); b=((d-1)*d+c,(d-1)*d+c+1)
   if c%2==1:x.append(a)
   if c%2==0:x.append(b)
  for r in range(d-1):
   a=(r*d,(r+1)*d);b=(r*d+d-1,(r+1)*d+d-1)
   if r%2==0:z.append(a)
   if r%2==1:z.append(b)
  self.xchecks=x;self.zchecks=z;self.m=len(x);self.k=1
  assert self.m == (d*d-1)//2,(d,len(x))
  assert len(z)==self.m
  self.check_vars=[np.asarray(q,np.int32) for q in x]
  col=[[] for _ in range(self.n)]
  for i,row in enumerate(x):
   for q in row:col[q].append(i)
  self.column_checks=[np.asarray(z,np.int32) for z in col]
  self.logical_x=np.asarray([r*d for r in range(d)],dtype=np.int32)
  self.logical_z=np.asarray([c for c in range(d)],dtype=np.int32)
  # all X/Z checks commute in CSS
  from collections import Counter
  parity=Counter()
  for b in z:
   ids=[int(i) for q in b for i in self.column_checks[q]]
   assert all(v%2==0 for v in Counter(ids).values()),(d,b)
  self.check_padded=np.array([list(q)+[self.n]*(4-len(q)) for q in x],np.int32)
  for a in x:assert len(set(a).intersection(self.logical_z))%2==0
  for a in z:assert len(set(a).intersection(self.logical_x))%2==0
  assert len(set(self.logical_x).intersection(self.logical_z))==1
  if d<=19:
   hx=np.zeros((len(x),d*d),np.uint8);hz=np.zeros((len(z),d*d),np.uint8)
   for i,a in enumerate(x):hx[i,list(a)]=1
   for i,a in enumerate(z):hz[i,list(a)]=1
   assert gf_rank(hx)==self.m and gf_rank(hz)==self.m
   assert d*d-2*self.m==1
   self.hx=hx;self.hz=hz
  else:self.hx=None;self.hz=None
 def syndrome(self,error):
  e=np.asarray(error,dtype=np.uint8)
  pad=np.pad(e,[(0,0)]*(e.ndim-1)+[(0,1)])
  return np.bitwise_xor.reduce(pad[...,self.check_padded],axis=-1)
 def logical_label(self,residual):
  r=np.asarray(residual,np.uint8)
  return np.bitwise_xor.reduce(r[...,self.logical_x],axis=-1)
 def logical_failure(self,residual):return bool(self.logical_label(residual))

if __name__=='__main__':
 for d in (3,5,15,19,101):
  c=SurfaceCode(d);print(d,c.n,c.m,'ok',flush=True)
