"""Real Bivariate Bicycle CSS code, Z-noise and logical failure checks.

Published BB polynomial constructions from Bravyi et al. 2024.
All syndrome/correction/logical outcomes computed from GF(2) parity checks.
"""
import numpy as np
from dataclasses import dataclass
from scipy.sparse import csr_matrix

CODES={
 72: (6,6,(3,1,2),(3,1,2),6),
 144:(12,6,(3,1,2),(3,1,2),12),
 288:(12,12,(3,2,7),(3,1,2),18),
}

def gf_rank(matrix):
 a=np.array(matrix,dtype=np.uint8,copy=True)
 nr,nc=a.shape;r=0
 for c in range(nc):
  ix=np.flatnonzero(a[r:,c])
  if len(ix)==0:continue
  j=r+ix[0]; a[[r,j]]=a[[j,r]]
  others=np.flatnonzero(a[:,c]);others=others[others!=r]
  if len(others):a[others]^=a[r]
  r+=1
  if r==nr:break
 return r

class PivotBasis:
 """Linear GF2 basis of packed-int binary rows, with logical coordinate annotations."""
 def __init__(self):self.piv={}
 def add(self,v,tag=0):
  v=int(v);tag=int(tag)
  while v:
   i=v.bit_length()-1
   if i in self.piv:
    b,t=self.piv[i];v^=b;tag^=t
   else:
    self.piv[i]=(v,tag);return True
  return False
 def reduce(self,v):
  v=int(v);tag=0
  while v:
   i=v.bit_length()-1
   if i not in self.piv:return v,tag
   b,t=self.piv[i];v^=b;tag^=t
  return 0,tag

def packed(arr):
 return sum(int(x)<<i for i,x in enumerate(arr))

def unpack(x,n):return np.fromiter(((x>>i)&1 for i in range(n)),dtype=np.uint8,count=n)

def construct_code(n):
 l,m, aa, bb, distance=CODES[n];g=l*m
 I=np.eye(l,dtype=np.uint8);J=np.eye(m,dtype=np.uint8)
 X=np.kron(np.roll(I,1,axis=1),J)%2
 Y=np.kron(I,np.roll(J,1,axis=1))%2
 def op(base,power):return np.linalg.matrix_power(base,power)%2
 A=(op(X,aa[0])+op(Y,aa[1])+op(Y,aa[2]))%2
 B=(op(Y,bb[0])+op(X,bb[1])+op(X,bb[2]))%2
 hx=np.concatenate([A,B],axis=1).astype(np.uint8)
 hz=np.concatenate([B.T,A.T],axis=1).astype(np.uint8)
 assert not (hx@hz.T%2).any()
 k=n-gf_rank(hx)-gf_rank(hz)
 assert k==12,(n,k)
 return BBCode(n,distance,hx,hz,k)

@dataclass
class BBCode:
 n:int;distance:int;hx:np.ndarray;hz:np.ndarray;k:int
 def __post_init__(self):
  self.m=self.hx.shape[0]
  self.sparse=csr_matrix(self.hx)
  self.column_checks=[np.flatnonzero(self.hx[:,i]).astype(np.int32) for i in range(self.n)]
  self.check_vars=[np.flatnonzero(self.hx[i]).astype(np.int32) for i in range(self.m)]
  # GF2 stabilizer and quotient kernel bases.
  self.stab=PivotBasis()
  for row in self.hz:self.stab.add(packed(row))
  rows=[packed(row) for row in self.hx]
  echelon={};pivots=[]
  for row in rows:
   x=row
   while x:
    c=x.bit_length()-1
    if c in echelon:x^=echelon[c]
    else:echelon[c]=x;pivots.append(c);break
  free=sorted(set(range(self.n))-set(pivots))
  full=PivotBasis()
  for row in self.hz:full.add(packed(row))
  logical=[]
  # every free variable generates a kernel vector when solving by leading pivot
  for f in free:
   x=1<<f
   for p in sorted(pivots):
    if (x & echelon[p]).bit_count()%2:x^=1<<p
   # check (Hx @ x) == 0 (necessary for true logical basis)
   check=all(((rr & x).bit_count()%2)==0 for rr in rows)
   if not check:raise AssertionError('invalid computed nullspace generator')
   if len(logical)<self.k and full.add(x,1<<len(logical)):
    logical.append(x)
  assert len(logical)==self.k,(self.n,len(logical))
  self.logical=logical
  self.full=full
  assert len(full.piv)==self.n-gf_rank(self.hx)

 def syndrome(self,error):return (self.hx@np.asarray(error,dtype=np.uint8)%2).astype(np.uint8)
 def logical_label(self,residual):
  rr,tag=self.full.reduce(packed(residual))
  if rr:raise AssertionError('residual is not in kernel of Hx')
  return unpack(tag,self.k)
 def logical_failure(self,residual):return bool(self.logical_label(residual).any())
 def correction_logical(self,correction,truth):
  assert np.array_equal(self.syndrome(correction),self.syndrome(truth))
  return self.logical_label(correction^truth)


def make_banks(code,minimum_size=0.20):
 """Four physical, distinct, equal-count, disjoint ZZ-pair banks.

 Pair supports from shared X check row; permutation creates deterministic banks.
 No test-derived or decoder-derived information. Not local in 2D hardware.
 """
 n=code.n
 candidates=[]
 for j,check in enumerate(code.check_vars):
  for i,u in enumerate(check):
   for v in check[i+1:]:
    if u<v:candidates.append((int(u),int(v)))
 candidates=sorted(set(candidates))
 target=int(round(n*minimum_size))
 banks=[]
 for kind in range(4):
  # Deterministic bank construction with different orderings (not tuning on test errors).
  order=sorted(candidates,key=lambda pair:(((pair[0]*1171+pair[1]*3187+kind*7271+(pair[0]^pair[1])*kind*97)%100003),pair))
  used=set();pairs=[]
  for u,v in order:
   if u not in used and v not in used:
    pairs.append((u,v));used.add(u);used.add(v)
   if len(pairs)==target:break
  assert len(pairs)==target,(n,kind,len(pairs),target)
  banks.append(tuple(sorted(pairs)))
 assert len(set(banks))==4
 return banks

class BBNoise:
 def __init__(self,code,p=.055,r=.035):
  self.code=code;self.p=p;self.r=r
  if not 0<r<=p<.5:raise ValueError('invalid physical p/r')
  self.banks=make_banks(code)
  self.singles=[];self.U=np.empty((code.m,4))
  for k,pairs in enumerate(self.banks):
   t=np.full(code.n,p)
   for u,v in pairs:t[u]=t[v]=(p-r)/(1-2*r)
   self.singles.append(t)
   # parity characteristic factor gives exact marginal firing prob
   for a,qs in enumerate(code.check_vars):
    overlap=set(qs.tolist());z=float(np.prod(1-2*t[qs]))
    for u,v in pairs:
     if (u in overlap)^(v in overlap):z*=1-2*r
    self.U[a,k]=(1-z)/2

 def sample(self,regimes,rng):
  regimes=np.asarray(regimes,int);N=len(regimes);E=np.zeros((N,self.code.n),dtype=np.uint8)
  for k in range(4):
   ids=np.flatnonzero(regimes==k)
   if not len(ids):continue
   e=(rng.random((len(ids),self.code.n))<self.singles[k]).astype(np.uint8)
   for u,v in self.banks[k]:
    b=(rng.random(len(ids))<self.r).astype(np.uint8)
    e[:,u]^=b;e[:,v]^=b
   E[ids]=e
  return E
