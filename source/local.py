import numpy as np, json, argparse, time
from scipy.optimize import minimize
from scipy.special import xlogy
from pathlib import Path
from surface import SurfaceCode
from mechanism_bp import MechanismCode
from scalable import FastBP, forest_osd, bp_llr
from surface_run import PI0, TEST
from numba import njit

# 4x4 tile: four X plaquettes, plus a central X check. Groups 0,1
# have identical coverage but opposite pair orientations; groups 2,3
# have fewer correlated plaquettes. No target labels used in training.
W=4
checks=[(i*W+j,i*W+j+1,(i+1)*W+j,(i+1)*W+j+1) for i in range(W-1) for j in range(W-1) if (i+j)%2==0]
plaquettes=[(i*W+j,i*W+j+1,(i+1)*W+j,(i+1)*W+j+1) for i in (0,2) for j in (0,2)]
def banks_for(family):
 b=[]
 if W==2:
  # Single complete X plaquette: two disjoint pair orientations, then
  # one-pair controls with different coverage. Same p on all qubits.
  return [((0,2),(1,3)), ((0,1),(2,3)), ((0,2),), ((0,1),)]
 for k in range(4):
  pairs=[]
  for j,(a,c,d,e) in enumerate(plaquettes):
   if family=='full': active=(k<2 or j%2==k%2)
   elif family=='sparse': active=(j<3 if k<2 else j%2==k%2)
   elif family=='mixed': active=(k<2 or j//2==k%2)
   else: raise ValueError(family)
   if not active:continue
   vertical=(k==0 or k==2) ^ (family=='mixed' and j%2==1)
   pairs.extend([(a,d),(c,e)] if vertical else [(a,c),(d,e)])
  b.append(tuple(pairs))
 return b

def laws(p,r,family):
 banks=banks_for(family);pairs=sorted(set(sum((list(b) for b in banks),[])))
 H=np.zeros((len(checks),W*W),np.uint8)
 for i,z in enumerate(checks): H[i,list(z)]=1
 F=np.concatenate([H,np.stack([H[:,i]^H[:,j] for i,j in pairs],axis=1)],axis=1)
 mask=(F*(1<<np.arange(len(checks)))[:,None]).sum(0);ns=1<<len(checks);ix=np.arange(ns)
 rates=np.full((4,F.shape[1]),0.);rates[:,:W*W]=p
 for k,b in enumerate(banks):
  for i,j in b:
   rates[k,[i,j]]=(p-r)/(1-2*r);rates[k,W*W+pairs.index((i,j))]=r
 def conv(rr,skip=-1):
  a=np.zeros(ns);a[0]=1
  for j,t in enumerate(rr):
   if j!=skip:a=(1-t)*a+t*a[ix^mask[j]]
  return a
 prob=np.stack([conv(rr) for rr in rates]); joint=np.stack([np.stack([t*conv(rr,j)[ix^mask[j]] for j,t in enumerate(rr)],axis=-1) for rr in rates])
 return pairs,rates,prob,joint,H

def solve(p,r,family,history,anchor=.455):
 pairs,rates,P,J,H=laws(p,r,family);ns=P.shape[1]
 # Local previous syndrome and current syndrome are independent given persistent regime.
 # For history-only inference current syndrome is deliberately excluded.
 if history=='current': A=P; B=J
 elif history=='past': A=P; B=P[:,:,None]*rates[:,None,:]
 elif history=='both': A=(P[:,:,None]*P[:,None,:]).reshape(4,-1);B=(P[:,:,None,None]*J[:,None,:,:]).reshape(4,-1,J.shape[-1])
 elif history=='none': A=np.ones((4,1));B=rates[:,None,:]
 else:raise ValueError(history)
 U=P@(((np.arange(ns)[:,None]>>np.arange(H.shape[0]))&1).astype(float));U=U.T
 # Match KL maximum rare reach, not merely the proportional anchor.
 x=PI0.copy();x[0]=anchor;x[1:]*=(1-anchor)/(1-PI0[0]);u0=U@PI0
 def div(w,kind):
  if kind=='kl':return float(np.sum(xlogy(w,np.maximum(w,1e-300)/PI0)))
  a=np.clip(U@w,1e-12,1-1e-12);b=np.clip(u0,1e-12,1-1e-12)
  return float(np.mean(xlogy(a,a/b)+xlogy(1-a,(1-a)/(1-b))))
 def opt(fun,kind,rad,jac=None):
  ans=minimize(fun,PI0.copy(),jac=jac,method='SLSQP',bounds=[(0,1)]*4,constraints=[{'type':'eq','fun':lambda w:w.sum()-1},{'type':'ineq','fun':lambda w:rad-div(w,kind)}],options={'maxiter':150,'ftol':1e-11})
  if not ans.success and (abs(ans.x.sum()-1)>1e-6 or div(ans.x,kind)>rad+1e-6): raise RuntimeError(str(ans))
  return np.maximum(ans.x,0)/np.maximum(ans.x,0).sum()
 sr=div(x,'sr');reach=opt(lambda w:-w[0],'sr',sr)[0];z=PI0.copy();z[0]=min(reach,1);z[1:]*=(1-z[0])/(1-PI0[0]);kl=div(z,'kl')
 def table(w): return np.clip(np.einsum('k,kof->of',w,B)/np.maximum(w@A,1e-300)[:,None],1e-5,1-1e-5)
 def risks(q):return (-np.einsum('kof,of->k',B,np.log(q))-np.einsum('kof,of->k',A[:,:,None]-B,np.log1p(-q)))/B.shape[-1]
 base=np.array([risks(table(w))[k] for k,w in enumerate(np.eye(4))]); models={'mechanism_fixed':rates[1:2], 'erm':table(PI0)}; weights={'erm':PI0.tolist()}
 for name,kind,rad,ex in [('kl','kl',.12,False),('kl_matched','kl',kl,False),('sr','sr',sr,False),('kl_excess','kl',kl,True),('sr_excess','sr',sr,True)]:
  b=base if ex else np.zeros(4)
  # concave dual max_w min_q sum w R_k(q)-w b; exact local lookup learner.
  w=opt(lambda w:-w@(risks(table(w))-b),kind,rad,jac=lambda w:-(risks(table(w))-b));models[name]=table(w);weights[name]=w.tolist()
 return pairs,rates,models,dict(U=U.tolist(),rank=int(np.linalg.matrix_rank(np.vstack([U,np.ones(4)]))),rare_common_gap=float(np.max(abs(U[:,0]-U[:,1]))),sr_radius=sr,kl_radius=kl,rare_reach=reach,weights=weights,local_group_entropy=base.tolist())

class Decoder:
 def __init__(self,c,pairs,iters):
  self.c=c;self.ext=MechanismCode(c,pairs);self.bp=FastBP(self.ext,np.full(self.ext.n,.1),iters);self.pairs=np.asarray(pairs)
 def one(self,s,rate):
  b=self.bp.bp;rate=np.clip(rate,1e-5,.49999);llr=np.log((1-rate)/rate)
  h,p,ok,_=bp_llr(b.n,b.m,b.echeck,b.evar,b.cp,b.ce,b.vp,b.ve,s,llr,b.iterations,.35)
  if not ok:h=forest_osd(h,p,s,self.bp.ends,b.m)
  out=h[:self.c.n].copy()
  if len(self.pairs):
   # union pairs overlap, so use xor.at (not advanced indexing ^=).
   np.bitwise_xor.at(out,self.pairs[:,0],h[self.c.n:]);np.bitwise_xor.at(out,self.pairs[:,1],h[self.c.n:])
  return out

def run(d,p,r,rt,family,history,n,seed,iters,output):
 start=time.monotonic();c=SurfaceCode(d);pairs,rates,models,meta=solve(p,r,family,history);_,target,_,_,_=laws(p,rt,family)
 tiles=np.array([[ (i+a)*d+j+b for a in range(W) for b in range(W)] for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)],int)
 lookup={tuple(sorted(v)):i for i,v in enumerate(c.xchecks)}
 ci=np.array([[lookup[tuple(sorted(t[list(z)]))] for z in checks] for t in tiles]);ps=np.asarray(pairs)
 global_pairs=tiles[:,ps].reshape(-1,2);base=Decoder(c,[],iters);dec=Decoder(c,global_pairs,iters)
 # compile before evaluation
 base.one(np.zeros(c.m,np.uint8),np.full(c.n,p));dec.one(np.zeros(c.m,np.uint8),np.full(dec.ext.n,.05))
 rng=np.random.default_rng(seed); failures={k:[] for k in ['BP_OSD0']+list(models)}; diag=[];mask=1<<np.arange(len(checks));ns=1<<len(checks)
 for j in range(n):
  group=rng.choice(4,len(tiles),p=TEST); rr=target[group]
  def draw():
   h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);local=h[:,:W*W].copy()
   for z,(u,v) in enumerate(pairs):local[:,u]^=h[:,W*W+z];local[:,v]^=h[:,W*W+z]
   e[tiles]=local;return e,c.syndrome(e)
  _,past=draw();e,s=draw();y=int(c.logical_label(e));idx=s[ci]@mask;prev=past[ci]@mask
  idx={'current':idx,'past':prev,'both':prev*ns+idx,'none':np.zeros_like(idx)}[history]
  out=base.one(s,np.full(c.n,p));assert np.array_equal(c.syndrome(out),s);failures['BP_OSD0'].append(int(c.logical_label(out))!=y)
  for name,table in models.items():
   q=np.broadcast_to(table,(len(tiles),table.shape[1])) if name=='mechanism_fixed' else table[idx]
   pri=np.full(dec.ext.n,p);pri[tiles]=q[:,:W*W];pri[c.n:]=q[:,W*W:].ravel();out=dec.one(s,pri)
   assert np.array_equal(c.syndrome(out),s);failures[name].append(int(c.logical_label(out))!=y)
  if (j+1)%100==0:print(d,family,history,seed,j+1,round(time.monotonic()-start,1),flush=True)
 result=dict(d=d,p=p,r=r,rt=rt,family=family,history=history,seed=seed,n=n,iters=iters,tiles=len(tiles),metadata=meta,ler={k:float(np.mean(v)) for k,v in failures.items()},failures={k:list(map(int,v)) for k,v in failures.items()},seconds=time.monotonic()-start)
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2));print('RESULT',d,family,history,seed,result['ler'],flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--d',type=int,required=True);a.add_argument('--p',type=float,default=.16);a.add_argument('--r',type=float,default=.15);a.add_argument('--rt',type=float,default=.159);a.add_argument('--family',default='full');a.add_argument('--history',default='current');a.add_argument('--n',type=int,default=100);a.add_argument('--seed',type=int,default=101);a.add_argument('--iters',type=int,default=12);a.add_argument('--out',type=Path,required=True);a0=a.parse_args();run(a0.d,a0.p,a0.r,a0.rt,a0.family,a0.history,a0.n,a0.seed,a0.iters,a0.out)
