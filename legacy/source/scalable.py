"""Scalable graphlike OSD and local coset mass approximation for rotated surface codes.
All corrections and labels are computed, not stored. Source-only feature fitting.
"""
import numpy as np
from numba import njit
from scipy.special import logsumexp, expit
from surface import SurfaceCode
from surface_run import SurfaceNoise, PI0, TEST, geometry, environments
from screen_physical_banks import SpecChannel
from mechanism_bp import MechanismCode
from bp_osd import BP_OSD0,bp_llr

@njit(cache=True)
def root(p,x):
 while p[x]!=x:
  p[x]=p[p[x]]; x=p[x]
 return x

@njit(cache=True)
def forest_osd(hard,post,syn,ends,m):
 # Greedy minimum-reliability independent graph incidence columns: spanning tree.
 # The virtual boundary has no parity constraint. Zero columns are ignored.
 parent=np.arange(m+1); selected=np.empty(m,np.int64); count=0
 for e in np.argsort(np.abs(post)):
  a,b=ends[e]; u=root(parent,a);v=root(parent,b)
  if u!=v:
   parent[u]=v;selected[count]=e;count+=1
   if count==m:break
 if count!=m:raise ValueError('rank deficient graph')
 adj=np.full((m+1,),-1,np.int64); nxt=np.empty(2*m,np.int64);edge=np.empty(2*m,np.int64);other=np.empty(2*m,np.int64)
 residual=np.zeros(m+1,np.uint8);residual[:m]=syn
 for j in range(len(hard)):
  a,b=ends[j]
  if hard[j]:residual[a]^=1;residual[b]^=1
 for j in range(m):
  e=selected[j];a,b=ends[e]
  nxt[2*j]=adj[a];adj[a]=2*j;edge[2*j]=e;other[2*j]=b
  nxt[2*j+1]=adj[b];adj[b]=2*j+1;edge[2*j+1]=e;other[2*j+1]=a
 order=np.empty(m+1,np.int64);order[0]=m;par=np.full(m+1,-1,np.int64);pe=np.full(m+1,-1,np.int64);par[m]=m
 n=1;i=0
 while i<n:
  a=order[i];j=adj[a]
  while j>=0:
   b=other[j]
   if par[b]<0:
    par[b]=a;pe[b]=edge[j];order[n]=b;n+=1
   j=nxt[j]
  i+=1
 if n!=m+1:raise ValueError('disconnected graph')
 out=hard.copy()
 for i in range(m,0,-1):
  a=order[i]
  if residual[a]:out[pe[a]]^=1;residual[par[a]]^=1
 return out

class FastBP:
 def __init__(self,code,rates,iters=16):
  self.bp=BP_OSD0(code,p=.1,iterations=iters,build_columns=False);self.llr=np.log((1-rates)/rates)
  self.ends=np.full((code.n,2),code.m,np.int64)
  for i,cc in enumerate(code.column_checks):
   if len(cc)>2:raise ValueError('not graphlike')
   self.ends[i,:len(cc)]=cc
 def decode(self,s):
  b=self.bp
  h,p,ok,_=bp_llr(b.n,b.m,b.echeck,b.evar,b.cp,b.ce,b.vp,b.ve,s,self.llr,b.iterations,.35)
  if not ok:h=forest_osd(h,p,s,self.ends,b.m)
  return h

@njit(cache=True)
def energy(err,fac,partner,logp):
 out=0.
 for i in range(len(err)):
  j=partner[i]
  if j>=0 and j<i:continue
  out+=logp[i,err[i]*2+(err[j] if j>=0 else 0)]
 return out

@njit(cache=True)
def delta(err,idx,ptr,qs,fs,fp,partner,logp):
 # each toggle touches at most 4 factors, including pair partners.
 s=0.
 for k in range(fp[idx],fp[idx+1]):
  i=fs[k];j=partner[i];a=err[i];b=err[j] if j>=0 else 0
  aa=a;bb=b
  for t in range(ptr[idx],ptr[idx+1]):
   if qs[t]==i:aa^=1
   if qs[t]==j:bb^=1
  s+=logp[i,aa*2+bb]-logp[i,a*2+b]
 return s

@njit(cache=True)
def toggle(err,idx,ptr,qs):
 for t in range(ptr[idx],ptr[idx+1]):err[qs[t]]^=1

@njit(cache=True)
def improve(err,ptr,qs,fs,fp,partner,logp,independent,sweeps):
 err=err.copy()
 for sweep in range(sweeps):
  nchange=0
  for idx in range(len(ptr)-1):
   v=delta(err,idx,ptr,qs,fs,fp,partner,logp)
   if v>1e-10:
    toggle(err,idx,ptr,qs);nchange+=1
  if nchange==0:break
 score=energy(err,fs,partner,logp);mass=score
 # exact sum over a noninteracting stabilizer subgroup around this correction.
 for idx in independent:
  v=delta(err,idx,ptr,qs,fs,fp,partner,logp)
  mass+=np.logaddexp(0.,v)
 return err,score,mass

@njit(cache=True)
def opposite(err,d,partner,logp):
 # Any horizontal row is a representative of logical Z for this code.
 # Choose the highest physical likelihood among these d representatives.
 best=-1e300;bestrow=0
 for r in range(d):
  v=0.
  for i in range(r*d,(r+1)*d):
   j=partner[i]
   if j>=r*d and j<(r+1)*d and j<i:continue
   a=i if j<0 or i<j else j
   b=partner[a];x=err[a];y=err[b] if b>=0 else 0
   xx=x ^ (1 if r*d<=a<(r+1)*d else 0)
   yy=y ^ (1 if r*d<=b<(r+1)*d else 0)
   v+=logp[a,xx*2+yy]-logp[a,x*2+y]
  if v>best:best=v;bestrow=r
 out=err.copy()
 for i in range(bestrow*d,(bestrow+1)*d):out[i]^=1
 return out

class LocalCoset:
 def __init__(self,code,bank,p,r):
  self.code=code; self.partner=np.full(code.n,-1,np.int64)
  for i,j in bank:self.partner[i]=j;self.partner[j]=i
  t=(p-r)/(1-2*r); l=np.empty((code.n,4))
  l[:]=np.log([1-p,1-p,p,p])
  for i,j in bank:
   pr=np.array([(1-r)*(1-t)**2+r*t*t,t*(1-t),t*(1-t),(1-r)*t*t+r*(1-t)**2]);l[i]=l[j]=np.log(pr)
  self.logp=l
  ptr=[0];qs=[];fp=[0];fs=[];used=set();ind=[]
  for k,z in enumerate(code.zchecks):
   qs.extend(z);ptr.append(len(qs));f=set(min(i,int(self.partner[i])) if self.partner[i]>=0 else i for i in z)
   fs.extend(sorted(f));fp.append(len(fs))
   if not (used&f):ind.append(k);used|=f
  self.args=tuple(np.asarray(x,np.int64) for x in (ptr,qs,fs,fp))+(self.partner,l,np.asarray(ind,np.int64),3)
 def calculate(self,e):
  return improve(e,*self.args)

@njit(cache=True)
def canonical(err,ptr,qs,independent):
 out=err.copy()
 for idx in independent:
  if out[qs[ptr[idx]]]:toggle(out,idx,ptr,qs)
 return out

class Experts:
 def __init__(self,code,ch,iters=16,pool=False):
  self.pool=pool
  self.c=code;self.ch=ch;self.base=FastBP(code,np.full(code.n,ch.p),iters)
  self.bps=[FastBP(MechanismCode(code,b),np.r_[ch.singles[k],np.full(len(b),ch.r)],iters) for k,b in enumerate(ch.banks)]
  self.cos=[LocalCoset(code,b,ch.p,ch.r) for b in ch.banks]
  self.pairs=[np.asarray(b,np.int64).reshape(-1,2) for b in ch.banks]
  if pool:
   # Common subgroup: physical factors touched by different subgroup generators
   # are disjoint under EVERY source model. No bank-dependent subgroup size.
   used=[set() for _ in self.cos];ind=[]
   for j in range(len(code.zchecks)):
    factors=[set(c.args[2][c.args[3][j]:c.args[3][j+1]]) for c in self.cos]
    if not any(u&f for u,f in zip(used,factors)):
     ind.append(j)
     for u,f in zip(used,factors):u.update(f)
   self.ind=np.asarray(ind,np.int64)
   for c in self.cos:c.args=c.args[:-2]+(self.ind,c.args[-1])
 def one(self,s):
  c=self.c; base=self.base.decode(s); b=int(c.logical_label(base));cand=[]
  for k,bp in enumerate(self.bps):
   z=bp.decode(s);e=z[:c.n].copy();pairs=self.pairs[k];e[pairs[:,0]]^=z[c.n:];e[pairs[:,1]]^=z[c.n:]
   cand.append(e)
  scores=np.empty((4,2));mass=np.empty((4,2))
  if self.pool:
   for k,cos in enumerate(self.cos):
    orbits=[{},{}];best=[-np.inf,-np.inf]
    for seed in cand+[base]:
     e,sc,ma=cos.calculate(seed);o=opposite(e,c.d,cos.partner,cos.logp);oo,sc2,ma2=cos.calculate(o)
     for x,v,w in [(e,sc,ma),(oo,sc2,ma2)]:
      b0=int(c.logical_label(x));key=canonical(x,cos.args[0],cos.args[1],self.ind).tobytes()
      if key in orbits[b0] and not np.isclose(orbits[b0][key],w,atol=1e-7):raise AssertionError('orbit mass inconsistent')
      orbits[b0][key]=w;best[b0]=max(best[b0],v)
    for bit in (0,1):scores[k,bit]=best[bit];mass[k,bit]=logsumexp(list(orbits[bit].values()))
   return scores,mass,b
  for k,cos in enumerate(self.cos):
   e,sc,ma=cos.calculate(cand[k]);bit=int(c.logical_label(e));o=opposite(e,c.d,cos.partner,cos.logp);oo,sc2,ma2=cos.calculate(o)
   scores[k,bit]=sc;scores[k,1-bit]=sc2;mass[k,bit]=ma;mass[k,1-bit]=ma2
  return scores,mass,b
 def estimate(self,s):
  a=np.empty((len(s),4,2));m=a.copy();b=np.empty(len(s),np.uint8)
  for i,z in enumerate(s):a[i],m[i],b[i]=self.one(z)
  return a,m,b

def make_channel(c,p,r,topology,swap=False):
 if topology=='standard':return SurfaceNoise(c,p,r,swap_primary=swap)
 if topology=='screened5':
  import json
  from pathlib import Path
  assert c.d==5
  config=Path(__file__).resolve().parents[1]/'exact_probability_decoder'/'config'/'noise_p16_r15.json'
  b=next(z['banks'] for z in json.loads(config.read_text()) if z['d']==5)
  return SpecChannel(c,b,p,r)
 if topology=='local_alias':
  # Localized changes (eight pair mechanisms per regime), common background.
  # Size-independent shifted patch avoids increasing the amount of observed
  # regime information as distance grows; common physical pair count fixed.
  d=c.d; row=2*((d//2)//2);a=[(row,j) for j in range(0,8,2)];b=[(row+2,j) for j in range(0,8,2)];assert d>=11
  reserved=set()
  for i,j in a+b:reserved.update([i*d+j,i*d+j+1,(i+1)*d+j,(i+1)*d+j+1])
  bg=[];used=set(reserved);target=int(.20*c.n)-8
  # shared vertical background, center columns prioritized as in standard bank
  edges=[(i,i+d) for i in range(d*(d-1))]
  for i,j in sorted(edges,key=lambda e:(abs(e[0]%d-(d-1)/2),e[0]//d,e[0]%d)):
   if i not in used and j not in used:
    bg.append((i,j));used.update((i,j))
   if len(bg)==target:break
  banks=[]
  for k in range(4):
   pairs=list(bg)
   for i,j in (a if k<2 else b):
    u=i*d+j;v=u+1;w=u+d;z=w+1
    pairs.extend([(u,v),(w,z)] if k%2==0 else [(u,w),(v,z)])
   banks.append(pairs)
  if swap:banks[0],banks[1]=banks[1],banks[0]
  return SpecChannel(c,banks,p,r)
 # Same X-plaquette coverage for rare/common, opposite pair orientation.
 # Alternate banks use shifted nonoverlapping X plaquettes. No outcome-dependent search.
 d=c.d; banks=[]
 for k in range(4):
  pairs=[];offset=0 if k<2 else 1
  for i in range(offset,d-1,2):
   for j in range(offset,d-1,2):
    a=i*d+j;b=a+1;cc=a+d;dd=cc+1
    # Sparse checkerboard of plaquettes, matched counts across all four banks.
    if (i//2+j//2)%2:continue
    if k%2==0:pairs.extend([(a,b),(cc,dd)])
    else:pairs.extend([(a,cc),(b,dd)])
  banks.append(pairs)
 n=min(map(len,banks));banks=[b[:n] for b in banks]
 if swap:banks[0],banks[1]=banks[1],banks[0]
 return SpecChannel(c,banks,p,r)

if __name__=='__main__':
 import time
 for d in [5,19,101]:
  c=SurfaceCode(d);ch=make_channel(c,.16,.15,'alias'); ex=Experts(c,ch); rng=np.random.default_rng(123);y=ch.sample(np.arange(8)%4,rng);s=c.syndrome(y);t=time.monotonic();a,m,b=ex.estimate(s);print(d,'time for 8',time.monotonic()-t,'alias',np.max(abs(ch.U[:,0]-ch.U[:,1])),flush=True)
  for i in range(8):
   x=ex.base.decode(s[i]);assert np.array_equal(c.syndrome(x),s[i]);
