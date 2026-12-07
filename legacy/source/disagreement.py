"""Source-only membership-disagreement weighted fixed local priors."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.special import softmax,xlogy
from local import W,checks,plaquettes,laws,PI0
from joint_local import JointDecoder,solve
from scalable import FastBP
from surface import SurfaceCode

def fit(p,r,seed,hist=8,lam=4):
 pairs,rates,P,_,H=laws(p,r,'sparse');ns=P.shape[1];J=[]
 F=np.concatenate([H,np.stack([H[:,i]^H[:,j] for i,j in pairs],axis=1)],axis=1)
 for a in plaquettes:
  G=np.zeros((4,16),int);G[np.arange(4),list(a)]=1
  G=np.concatenate([G,np.stack([G[:,i]^G[:,j] for i,j in pairs],axis=1)],axis=1)
  masks=(np.concatenate([F,G],axis=0)*(1<<np.arange(len(checks)+4))[:,None]).sum(0);ix=np.arange(ns*16);v=[]
  for rr in rates:
   z=np.eye(1,ns*16,0).ravel()
   for j,t in enumerate(rr):z=(1-t)*z+t*z[ix^masks[j]]
   v.append(z.reshape(16,ns).T)
  J.append(v)
 J=np.asarray(J).transpose(1,2,0,3);M=J.sum(1)
 assert np.allclose(J.sum(-1),P[:,:,None]);assert np.allclose(M.sum(-1),1)
 bits=(np.arange(16)[:,None]>>np.arange(4))&1
 parity=np.stack([bits[:,0]^bits[:,2],bits[:,0]^bits[:,1]],axis=-1)
 prob=np.einsum('ksaf,fb->ksab',J,parity)/P[:,:,None,None]
 dist=np.abs(prob[:,None]-prob[None,:]).mean(-1)
 rng=np.random.default_rng(seed+9081);n=512;g=np.repeat(np.arange(4),n)
 obs=np.concatenate([rng.choice(ns,(n,hist),p=P[k]) for k in range(4)])
 lp=np.log(P)[:,obs].sum(-1).T;m=softmax(lp,axis=1)
 ent=-np.sum(xlogy(m,m),axis=1)/np.log(4)
 mc=softmax(lp[:,None,:]+np.log(P.T)[None,:,:],axis=2)
 disagreement=.5*np.einsum('isk,isl,klsa->isa',mc,mc,dist,optimize=True)
 models={'Fixed ERM':np.einsum('k,kaf->af',PI0,M),'Fixed balanced':M.mean(0)}
 _,_,static,meta=solve(p,r,'sparse','none')
 for key,name in [('kl','Fixed KL-DRO'),('kl_excess','Fixed reach-KL+excess'),('sr','Fixed SR-DRO'),('sr_excess','Fixed SR-DRO+excess')]:models[name]=static[key][0]
 diagnostics={}
 for mode in ['entropy','disagreement']:
  score=np.broadcast_to(ent[:,None,None],disagreement.shape) if mode=='entropy' else disagreement
  mean=np.mean(np.sum(score*P[g,:,None],axis=1));weights=1+lam*score/max(mean,1e-15)
  avg=np.stack([weights[g==k].mean(0) for k in range(4)])
  q=np.einsum('ksa,ksaf->af',avg,J)/4;q/=q.sum(-1,keepdims=True)
  assert np.allclose(q.sum(-1),1);models['Fixed '+mode+' weighted']=q
  diagnostics[mode]={'mean_score':float(mean),'lambda':lam,'mean_weight_per_group':np.sum(avg*P[:,:,None],axis=1).mean(1).tolist(),'max_prior_change_from_balanced':float(np.max(abs(q-models['Fixed balanced'])))}
 return pairs,P,M,models,diagnostics

def run(d,seed,n,p,r,rt,iters,out,hist=8,lam=4):
 start=time.monotonic();pairs,P,M,models,diag=fit(p,r,seed,hist,lam);c=SurfaceCode(d)
 _,rates,_,_,_=laws(p,rt,'sparse');tiles=np.array([[(i+a)*d+j+b for a in range(W) for b in range(W)] for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)],int)
 lookup={tuple(sorted(v)):i for i,v in enumerate(c.xchecks)};ci=np.array([[lookup[tuple(sorted(t[list(z)]))] for z in checks] for t in tiles]);blocks=tiles[:,np.array(plaquettes)].reshape(-1,4);mask=1<<np.arange(len(checks));prior=np.array([.45,.50,.03,.02]);rng=np.random.default_rng(seed);base=FastBP(c,np.full(c.n,p),iters);dec=JointDecoder(c,blocks,p,iters,0)
 fixed={k:np.tile(v,(len(tiles),1)) for k,v in models.items()}
 names=['BP+OSD0']+list(fixed)+['Membership only'];fail={k:[] for k in names}
 print('FIT',d,seed,diag,flush=True)
 for i in range(n):
  g=rng.choice(4,len(tiles),p=prior);rr=rates[g];lp=np.zeros((len(tiles),4))
  def draw():
   h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);loc=h[:,:16].copy()
   for j,(a,b) in enumerate(pairs):loc[:,a]^=h[:,16+j];loc[:,b]^=h[:,16+j]
   e[tiles]=loc;return e,c.syndrome(e)
  for _ in range(hist):
   _,past=draw();lp+=np.log(P[:,past[ci]@mask].T)
  e,s=draw();y=c.logical_label(e)
  def record(k,z):
   assert np.array_equal(c.syndrome(z),s);fail[k].append(int(c.logical_label(z)!=y))
  record('BP+OSD0',base.decode(s))
  for k,v in fixed.items():record(k,dec.one(s,v))
  record('Membership only',dec.one(s,np.einsum('ik,kaf->iaf',softmax(lp,axis=1),M).reshape(-1,16)))
  if (i+1)%5==0 or i+1==n:
   res=dict(d=d,seed=seed,n=i+1,p=p,r=r,rt=rt,hist=hist,iters=iters,lam=lam,target_pi=prior.tolist(),ler={k:float(np.mean(v)) for k,v in fail.items()},failures=fail,training=diag,seconds=time.monotonic()-start)
   Path(out).write_text(json.dumps(res,indent=2));print('PROGRESS',d,seed,i+1,round(time.monotonic()-start,2),res['ler'],flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--d',type=int,required=True);a.add_argument('--seed',type=int,required=True);a.add_argument('--n',type=int,default=20);a.add_argument('--p',type=float,default=.08);a.add_argument('--r',type=float,default=.07);a.add_argument('--rt',type=float,default=.079);a.add_argument('--iters',type=int,default=12);a.add_argument('--out',required=True);a.add_argument('--lam',type=float,default=4);z=a.parse_args();run(z.d,z.seed,z.n,z.p,z.r,z.rt,z.iters,z.out,lam=z.lam)
