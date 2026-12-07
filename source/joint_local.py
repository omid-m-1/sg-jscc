"""Local correlated-prior factor graph; source-only robust marginal log loss."""
import numpy as np, json, argparse, time
from scipy.optimize import minimize
from scipy.special import xlogy
from pathlib import Path
from local import W, checks, plaquettes, banks_for, laws, PI0, TEST, Decoder
from surface import SurfaceCode
from scalable import FastBP, forest_osd
from numba import njit

def solve(p,r,family,history,anchor=.455):
 pairs,rates,P,J,H=laws(p,r,family);ns=P.shape[1]
 # Exact joint P(local syndrome, physical 4-bit plaquette pattern), from
 # convolution of the independent physical events in each source regime.
 patterns=np.arange(16); jj=[]
 for a in plaquettes:
  mat=np.zeros((4,W*W),int);mat[np.arange(4),list(a)]=1
  F=np.concatenate([H,np.stack([H[:,i]^H[:,j] for i,j in pairs],axis=1)],axis=1)
  G=np.concatenate([mat,np.stack([mat[:,i]^mat[:,j] for i,j in pairs],axis=1)],axis=1)
  mask=(np.concatenate([F,G],axis=0)*(1<<np.arange(len(checks)+4))[:,None]).sum(0);ix=np.arange(ns*16)
  def conv(rr):
   b=np.zeros(ns*16);b[0]=1
   for j,t in enumerate(rr):b=(1-t)*b+t*b[ix^mask[j]]
   return b.reshape(16,ns).T
  jj.append(np.stack([conv(rr) for rr in rates]))
 J=np.stack(jj,axis=2);M=J.sum(axis=1);assert np.allclose(J.sum(-1),P[:,:,None]);assert np.allclose(M.sum(-1),1)
 if history=='none':A=np.ones((4,1));B=M[:,None,:,:]
 elif history=='past':A=P;B=P[:,:,None,None]*M[:,None,:,:]
 elif history=='current':A=P;B=J
 elif history=='both':A=(P[:,:,None]*P[:,None,:]).reshape(4,-1);B=(P[:,:,None,None,None]*J[:,None,:,:,:]).reshape(4,-1,4,16)
 else:raise ValueError(history)
 U=(P@(((np.arange(ns)[:,None]>>np.arange(H.shape[0]))&1).astype(float))).T
 x=PI0.copy();x[0]=anchor;x[1:]*=(1-anchor)/(1-PI0[0]);u0=U@PI0
 def div(w,kind):
  if kind=='kl':return float(np.sum(xlogy(w,np.maximum(w,1e-300)/PI0)))
  a=np.clip(U@w,1e-12,1-1e-12);b=np.clip(u0,1e-12,1-1e-12)
  return float(np.mean(xlogy(a,a/b)+xlogy(1-a,(1-a)/(1-b))))
 def opt(fun,kind,rad,jac=None):
  ans=minimize(fun,PI0.copy(),jac=jac,method='SLSQP',bounds=[(0,1)]*4,constraints=[{'type':'eq','fun':lambda w:w.sum()-1},{'type':'ineq','fun':lambda w:rad-div(w,kind)}],options={'maxiter':150,'ftol':1e-11})
  if not ans.success and (abs(ans.x.sum()-1)>1e-6 or div(ans.x,kind)>rad+1e-6):raise RuntimeError(str(ans))
  return np.maximum(ans.x,0)/np.maximum(ans.x,0).sum()
 sr=div(x,'sr');reach=opt(lambda w:-w[0],'sr',sr)[0];z=PI0.copy();z[0]=min(reach,1);z[1:]*=(1-z[0])/(1-PI0[0]);kl=div(z,'kl')
 def table(w):
  q=np.maximum(np.einsum('k,koaf->oaf',w,B),1e-15);return q/q.sum(-1,keepdims=True)
 def risks(q):return -np.einsum('koaf,oaf->k',B,np.log(q))/4
 base=np.array([risks(table(w))[k] for k,w in enumerate(np.eye(4))]); models={'mechanism_fixed':np.broadcast_to(M[1],(A.shape[1],4,16)), 'erm':table(PI0)};weights={'erm':PI0.tolist()}
 for name,kind,rad,ex in [('kl','kl',.12,False),('kl_matched','kl',kl,False),('sr','sr',sr,False),('kl_excess','kl',kl,True),('sr_excess','sr',sr,True)]:
  b=base if ex else np.zeros(4)
  w=opt(lambda w:-w@(risks(table(w))-b),kind,rad,jac=lambda w:-(risks(table(w))-b));models[name]=table(w);weights[name]=w.tolist()
 return pairs,rates,models,dict(U=U.tolist(),rank=int(np.linalg.matrix_rank(np.vstack([U,np.ones(4)]))),rare_common_gap=float(np.max(abs(U[:,0]-U[:,1]))),sr_radius=sr,kl_radius=kl,rare_reach=reach,weights=weights,local_group_entropy=base.tolist())

@njit(cache=True)
def factor_bp(n,m,ec,ev,cp,ce,vp,ve,s,pri,blocks,logprob,iters,mode):
 E=len(ec);q=np.zeros(E);rr=np.zeros(E);prior=pri.copy();post=prior.copy();hard=np.zeros(n,np.uint8);vmsg=np.zeros(n)
 # one joint factor per disjoint four-qubit block. Other qubits use fixed priors.
 for step in range(iters):
  for j in range(n):
   z=0.
   for i in range(vp[j],vp[j+1]):z+=rr[ve[i]]
   vmsg[j]=z
  for b in range(len(blocks)):
   a=blocks[b]; lp=logprob[b];mx=np.full((4,2),-1e100);den=np.zeros((4,2))
   # max-log marginalization or exact sum-product via logaddexp
   for k in range(16):
    z=lp[k]
    for u in range(4):
     if (k>>u)&1:z-=vmsg[a[u]]
    for u in range(4):
     bit=(k>>u)&1;v=z+(vmsg[a[u]] if bit else 0.)
     if mode==0:mx[u,bit]=max(mx[u,bit],v)
     else:mx[u,bit]=np.logaddexp(mx[u,bit],v)
   for u in range(4):prior[a[u]]=mx[u,0]-mx[u,1]
  for e in range(E):q[e]=prior[ev[e]]+vmsg[ev[e]]-rr[e]
  for a in range(m):
   for j in range(cp[a],cp[a+1]):
    ei=ce[j];sign=-1. if s[a] else 1.;mn=1e8
    for k in range(cp[a],cp[a+1]):
     ej=ce[k]
     if ej==ei:continue
     z=q[ej];sign*=(-1. if z<0 else 1.);mn=min(mn,abs(z))
    rr[ei]=.35*rr[ei]+.65*sign*mn*.78
  for j in range(n):
   z=prior[j]
   for i in range(vp[j],vp[j+1]):z+=rr[ve[i]]
   post[j]=z;hard[j]=z<0
  ok=True
  for a in range(m):
   parity=0
   for j in range(cp[a],cp[a+1]):parity^=hard[ev[ce[j]]]
   if parity!=s[a]:ok=False;break
  if ok:return hard,post,True
 return hard,post,False

@njit(cache=True)
def optimize_coset(h,logprob,fac,bit,ptr,fi,mi,rows,rmasks,rfac,prior,passes):
 # All factors are disjoint, so the delta of a stabilizer or logical row
 # is an exact probability ratio under the factorized decoding model.
 pattern=np.zeros(len(logprob),np.int64)
 for j in range(len(h)):
  if h[j]:pattern[fac[j]]^=bit[j]
 for _ in range(passes):
  changed=0
  for j in range(len(ptr)-1):
   delta=0.
   for a in range(ptr[j],ptr[j+1]):
    f=fi[a];v=pattern[f];delta+=logprob[f,v^mi[a]]-logprob[f,v]
   if delta>1e-9:
    changed+=1
    for a in range(ptr[j],ptr[j+1]):pattern[fi[a]]^=mi[a]
  if not changed:break
 # A logical row flip is a syndrome-preserving change of logical class.
 # Refine the best such alternative, then choose the higher probability.
 best=-1e100;chosen=0
 for j in range(len(rows)-1):
  delta=0.
  for a in range(rows[j],rows[j+1]):
   f=rfac[a];v=pattern[f];delta+=logprob[f,v^rmasks[a]]-logprob[f,v]
  if delta>best:best=delta;chosen=j
 alt=pattern.copy()
 for a in range(rows[chosen],rows[chosen+1]):alt[rfac[a]]^=rmasks[a]
 for _ in range(passes):
  changed=0
  for j in range(len(ptr)-1):
   delta=0.
   for a in range(ptr[j],ptr[j+1]):
    f=fi[a];v=alt[f];delta+=logprob[f,v^mi[a]]-logprob[f,v]
   if delta>1e-9:
    changed+=1
    for a in range(ptr[j],ptr[j+1]):alt[fi[a]]^=mi[a]
  if not changed:break
 delta=0.
 for f in range(len(pattern)):delta+=logprob[f,alt[f]]-logprob[f,pattern[f]]
 if delta>1e-9:pattern=alt
 return np.asarray([(pattern[fac[j]]&bit[j])!=0 for j in range(len(h))],np.uint8)

class JointDecoder:
 def __init__(self,c,blocks,p,iters,mode):
  self.c=c;self.bp=FastBP(c,np.full(c.n,p),iters);self.blocks=blocks;self.pri=np.full(c.n,np.log((1-p)/p));self.mode=mode;self.refine=mode>=2;self.mode=mode%2
  fac=np.full(c.n,-1,int);bit=np.ones(c.n,int)
  for j,b in enumerate(blocks):fac[b]=j;bit[b]=1<<np.arange(4)
  outside=np.flatnonzero(fac<0);fac[outside]=len(blocks)+np.arange(len(outside));self.extra=np.full((len(outside),16),-1e100);self.extra[:,0]=np.log(1-p);self.extra[:,1]=np.log(p)
  def masks(sets):
   ptr=[0];fi=[];mi=[]
   for z in sets:
    m={}
    for j in z:m[fac[j]]=m.get(fac[j],0)^bit[j]
    fi.extend(m);mi.extend(m.values());ptr.append(len(fi))
   return np.array(ptr),np.array(fi),np.array(mi)
  ptr,fi,mi=masks(c.zchecks);rows,rfac,rmasks=masks([range(i*c.d,(i+1)*c.d) for i in range(c.d)])
  self.refine_args=(fac,bit,ptr,fi,mi,rows,rmasks,rfac,self.pri,3)
 def one(self,s,rate):
  b=self.bp.bp;h,p,ok=factor_bp(b.n,b.m,b.echeck,b.evar,b.cp,b.ce,b.vp,b.ve,s,self.pri,self.blocks,np.log(np.maximum(rate,1e-15)),b.iterations,self.mode)
  if not ok:h=forest_osd(h,p,s,self.bp.ends,b.m)
  if self.refine:h=optimize_coset(h,np.concatenate([np.log(np.maximum(rate,1e-15)),self.extra]),*self.refine_args)
  return h

def run(d,p,r,rt,family,history,n,seed,iters,mode,output,target_pi=TEST):
 start=time.monotonic();c=SurfaceCode(d);pairs,rates,models,meta=solve(p,r,family,history);_,target,_,_,_=laws(p,rt,family)
 tiles=np.array([[ (i+a)*d+j+b for a in range(W) for b in range(W)] for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)],int)
 lookup={tuple(sorted(v)):i for i,v in enumerate(c.xchecks)};ci=np.array([[lookup[tuple(sorted(t[list(z)]))] for z in checks] for t in tiles]);blocks=tiles[:,np.array(plaquettes)].reshape(-1,4)
 base=Decoder(c,[],iters);dec=JointDecoder(c,blocks,p,iters,mode);base.one(np.zeros(c.m,np.uint8),np.full(c.n,p));dec.one(np.zeros(c.m,np.uint8),np.full((len(blocks),16),1/16))
 rng=np.random.default_rng(seed);failures={k:[] for k in ['BP_OSD0']+list(models)};mask=1<<np.arange(len(checks));ns=1<<len(checks)
 for j in range(n):
  group=rng.choice(4,len(tiles),p=target_pi);rr=target[group]
  def draw():
   h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);local=h[:,:W*W].copy()
   for z,(u,v) in enumerate(pairs):local[:,u]^=h[:,W*W+z];local[:,v]^=h[:,W*W+z]
   e[tiles]=local;return e,c.syndrome(e)
  _,past=draw();e,s=draw();y=int(c.logical_label(e));idx=s[ci]@mask;prev=past[ci]@mask
  idx={'current':idx,'past':prev,'both':prev*ns+idx,'none':np.zeros_like(idx)}[history]
  out=base.one(s,np.full(c.n,p));assert np.array_equal(c.syndrome(out),s);failures['BP_OSD0'].append(int(c.logical_label(out))!=y)
  for name,table in models.items():
   out=dec.one(s,table[idx].reshape(-1,16));assert np.array_equal(c.syndrome(out),s);failures[name].append(int(c.logical_label(out))!=y)
  if (j+1)%100==0:print(d,family,history,seed,j+1,round(time.monotonic()-start,1),flush=True)
 result=dict(d=d,p=p,r=r,rt=rt,family=family,history=history,seed=seed,n=n,iters=iters,mode=mode,target_pi=list(target_pi),tiles=len(tiles),metadata=meta,ler={k:float(np.mean(v)) for k,v in failures.items()},failures={k:list(map(int,v)) for k,v in failures.items()},seconds=time.monotonic()-start)
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2));print('RESULT',d,family,history,seed,result['ler'],flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--d',type=int,required=True);a.add_argument('--p',type=float,default=.16);a.add_argument('--r',type=float,default=.15);a.add_argument('--rt',type=float,default=.159);a.add_argument('--family',default='full');a.add_argument('--history',default='past');a.add_argument('--n',type=int,default=100);a.add_argument('--seed',type=int,default=101);a.add_argument('--iters',type=int,default=12);a.add_argument('--mode',type=int,default=0);a.add_argument('--target-pi',nargs=4,type=float,default=TEST.tolist());a.add_argument('--out',type=Path,required=True);z=a.parse_args();run(z.d,z.p,z.r,z.rt,z.family,z.history,z.n,z.seed,z.iters,z.mode,z.out,np.array(z.target_pi))
