"""Factorized physical-mechanism BP+OSD-0 for correlated ZZ surface-code channels.

Mechanism variables are independent Bernoulli singles and joint-pair events;
a 2-qubit ZZ fault contributes an XOR syndrome column H[:,u]^H[:,v].
The decoded extended mechanism vector maps to a genuine syndrome-valid Z correction.
"""
import numpy as np
from bp_osd import BP_OSD0

class MechanismCode:
 def __init__(self,code,pairs,logical_constraint=False):
  self.base=code;self.n=code.n+len(pairs);self.m=code.m+int(logical_constraint)
  self.logical_constraint=logical_constraint
  self.pairs=tuple(pairs)
  checks=[list(z.tolist()) for z in code.check_vars]
  cols=[set(int(x) for x in z) for z in code.column_checks]
  for j,(u,v) in enumerate(pairs):
   affected=cols[u]^cols[v]
   for a in affected:checks[a].append(code.n+j)
  if logical_constraint:
   ls=set(map(int,code.logical_x))
   extra=list(map(int,code.logical_x))
   for j,(u,v) in enumerate(pairs):
    if (u in ls)^(v in ls):extra.append(code.n+j)
   checks.append(extra)
  self.check_vars=[np.asarray(z,np.int32) for z in checks]
  cols=[[] for _ in range(self.n)]
  for a,row in enumerate(checks):
   for j in row:cols[j].append(a)
  self.column_checks=[np.asarray(z,np.int32) for z in cols]
 def syndrome(self,faults):
  x=np.asarray(faults,np.uint8)
  return np.fromiter((np.bitwise_xor.reduce(x[q]) if len(q) else 0 for q in self.check_vars),dtype=np.uint8,count=self.m)
 def physical(self,faults):
  z=np.asarray(faults,np.uint8);x=z[:self.base.n].copy()
  for j,(u,v) in enumerate(self.pairs):
   x[u]^=z[self.base.n+j];x[v]^=z[self.base.n+j]
  return x

class MechanismDecoder:
 def __init__(self,code,bank,singles,pair_rate,iterations=24,logical_constraint=False):
  self.ext=MechanismCode(code,bank,logical_constraint=logical_constraint)
  self.base=code
  self.rates=np.r_[singles,np.full(len(bank),pair_rate)]
  self.llr=np.log((1-self.rates)/self.rates)
  self.bp=BP_OSD0(self.ext,p=float(np.mean(self.rates)),iterations=iterations)
 def decode(self,syndrome):
  z,post,meta=self.bp.decode(syndrome,prior_llr=self.llr)
  e=self.ext.physical(z)
  if not np.array_equal(self.ext.syndrome(z),syndrome):raise AssertionError('mechanism correction syndrome invalid')
  energy=float(z@self.llr)
  return e,energy,meta
