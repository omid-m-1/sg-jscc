"""Source-only failure-contrast prior generation; fixed logical voting at deployment."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from scipy.special import softmax,expit,logsumexp
from scipy.optimize import minimize
from surface import SurfaceCode
from scalable import FastBP
from joint_local import JointDecoder
from local import W,plaquettes,laws,PI0
from disagreement import fit
FIX=['Fixed ERM','Fixed balanced','Fixed SR-DRO','Fixed SR-DRO+excess']; BASE='BP+OSD0'
Q=[]
for g in (0,2,3):
 for a in (.45,.70,.87):
  q=PI0.copy();q[g]=0;q*=(1-a)/q.sum();q[g]=a;Q.append(q)
Q=np.asarray(Q)
RULES={k:((np.arange(2**(2**k),dtype=np.uint32)[:,None]>>np.arange(2**k))&1).astype(np.uint8) for k in (2,4)}
def norm(x):return x/x.sum(-1,keepdims=True)
def run(d,seed,nfit,nval,ntest,nmix,p,r,rt,out):
 t=time.monotonic();c=SurfaceCode(d);pairs,P,M,models,di=fit(p,r,seed,8)
 _,train_rates,_,_,_=laws(p,r,'sparse');_,test_rates,_,_,_=laws(p,rt,'sparse')
 tiles=np.asarray([[(i+a)*d+j+b for a in range(W) for b in range(W)] for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)],int)
 blocks=tiles[:,np.array(plaquettes)].reshape(-1,4);b3=blocks.reshape(len(tiles),4,4);mask=1<<np.arange(4);base=FastBP(c,np.full(c.n,p),12);dec=JointDecoder(c,blocks,p,12,0)
 outside=np.setdiff1d(np.arange(c.n),tiles.ravel())
 def hist(e):
  pat=e[b3]@mask;return np.stack([np.bincount(pat[:,a],minlength=16) for a in range(4)])/len(tiles)
 priors={k:v for k,v in models.items() if k in FIX+['Fixed KL-DRO','Fixed reach-KL+excess','Fixed entropy weighted']}
 def draw(rng,rates,g):
  rr=rates[g];h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);loc=h[:,:16].copy()
  for j,(a,b) in enumerate(pairs):loc[:,a]^=h[:,16+j];loc[:,b]^=h[:,16+j]
  e[tiles]=loc;return e,c.syndrome(e),int(c.logical_label(e))
 def source_draw(n,s):
  rng=np.random.default_rng(s);return [draw(rng,train_rates,np.full(len(tiles),k)) for k in range(4) for _ in range(n)]
 def decode(ds,k,v=None,collect=False):
  ans=[];hh=[];ss=[];tab=None if v is None else np.tile(v,(len(tiles),1))
  for e,s,y in ds:
   x=base.decode(s) if k==BASE else dec.one(s,tab);assert np.array_equal(c.syndrome(x),s)
   ans.append(int(c.logical_label(x))^y)
   h=hist(x);ss.append(np.einsum('af,kaf->k',h,np.log(np.maximum(M,1e-14)))+x[outside].sum()*np.log(p/(1-p))/len(tiles))
   if collect:hh.append(h)
  return np.asarray(ans,np.uint8),np.asarray(hh),np.asarray(ss)
 fitset=source_draw(nfit,seed+800000);valset=source_draw(nval,seed+810000)
 truth=np.asarray([hist(e) for e,s,y in fitset]).reshape(4,nfit,4,16);train={};val={};c_hist={};trscore={};vascore={}
 for k in [BASE]+list(priors):
  train[k],c_hist[k],trscore[k]=decode(fitset,k,priors.get(k),collect=k in (BASE,'Fixed balanced'));val[k],_,vascore[k]=decode(valset,k,priors.get(k))
 print('BASE DONE',d,seed,round(time.monotonic()-t,1),flush=True)
 geninfo={};rng=np.random.default_rng(seed+820000)
 for a in (BASE,'Fixed balanced'):
  f=train[a].reshape(4,nfit).astype(float);C=c_hist[a].reshape(4,nfit,4,16);w=softmax(f.mean(1)/.10);anchor=np.einsum('k,kaf->af',w,M)
  den=f.sum(1)[:,None,None]+8;F=(np.einsum('kn,knaf->kaf',f,truth)+8*M)/den;G=(np.einsum('kn,knaf->kaf',f,C)+8*M)/den
  logratio=np.clip(np.log((np.einsum('k,kaf->af',w,F)+1e-8)/(np.einsum('k,kaf->af',w,G)+1e-8)),-2,2)
  for eta in (.5,1.):
   k=f'Residual {a} eta{eta}';priors[k]=norm(np.maximum(anchor,1e-10)*np.exp(eta*logratio));geninfo[k]={'weights':w.tolist(),'eta':eta,'anchor':a,'failure_rates':f.mean(1).tolist()}
 for g in range(4):priors[f'Expert {g}']=M[g]
 for j in range(4):priors[f'Random mixture {j}']=np.einsum('k,kaf->af',rng.dirichlet(np.ones(4)),M)
 for j,(k,g) in enumerate(geninfo.items()):
  a=np.einsum('k,kaf->af',np.asarray(g['weights']),M);lr=np.log(np.maximum(priors[k],1e-12)/np.maximum(a,1e-12));sh=np.stack([rng.permutation(row) for row in lr]);priors[f'Shuffled residual {j}']=norm(np.maximum(a,1e-10)*np.exp(sh))
 for k in priors:
  if k in train:continue
  train[k],_,trscore[k]=decode(fitset,k,priors[k]);val[k],_,vascore[k]=decode(valset,k,priors[k]);print('PROPOSAL',d,seed,k,round(time.monotonic()-t,1),flush=True)
 def risks(x,n):return x.reshape(4,n,-1).mean(1)
 def obj(R,rob):return (.9*(Q@R).max(0)+.1*R.mean(0)) if rob else R.mean(0)
 def sig(data,ks):
  z=np.zeros_like(data[BASE]);
  for i,k in enumerate(ks):z|=(data[k]^data[BASE])<<i
  return z
 def fitrule(ks,rob):
  z=sig(train,ks);rules=RULES[len(ks)];J=np.zeros((4,1<<len(ks),2));np.add.at(J,(np.repeat(np.arange(4),nfit),z,train[BASE]),1/nfit)
  R=J[:,:,1].sum(1)[:,None]+(J[:,:,0]-J[:,:,1])@rules.T;rule=rules[np.argmin(obj(R,rob)+1e-8*rules.sum(1))];vv=risks(val[BASE]^rule[sig(val,ks)],nval)[:,0];return rule,float(obj(vv,rob)),vv
 def choose(pool,rob=True):
  best=None
  for ks in itertools.combinations(pool,2):
   rule,v,rv=fitrule(ks,rob)
   if best is None or (v,rv.mean())<(best[0],best[1]):best=(v,float(rv.mean()),ks,rule)
  return {'val_obj':best[0],'val_mean':best[1],'candidates':list(best[2]),'rule':best[3].tolist()}
 # Shared cross-model physical scoring: each class gets its best candidate score
 # under each source law. Missing opposite classes have zero margin and a flag.
 def features(data,score,ks):
  z=sig(data,ks);names=[BASE]+list(ks);rel=np.stack([data[k]^data[BASE] for k in names],1);sc=np.stack([score[k] for k in names],1)
  lo=np.max(np.where(rel[:,:,None]==0,sc,-1e20),1);hi=np.max(np.where(rel[:,:,None]==1,sc,-1e20),1);margin=np.where((z!=0)[:,None],hi-lo,0.)
  return np.c_[np.eye(4)[z],margin]
 def fit_evidence(ks,rob):
  X=features(train,trscore,ks);Y=train[BASE].astype(float);mu=X.mean(0);sd=np.maximum(X.std(0),1e-8);X=np.c_[np.ones(len(X)),np.clip((X-mu)/sd,-10,10)]
  def loss(w):
   z=X@w;l=np.logaddexp(0,z)-Y*z;dr=(expit(z)-Y)[:,None]*X;R=l.reshape(4,nfit).mean(1);G=dr.reshape(4,nfit,-1).mean(1)
   if rob:
    a=Q@R;wq=softmax(a/.05);v=.9*.05*logsumexp(a/.05)+.1*R.mean();g=.9*wq@(Q@G)+.1*G.mean(0)
   else:v=R.mean();g=G.mean(0)
   return float(v+.02*np.sum(w[1:]**2)),g+np.r_[0,.04*w[1:]]
  w=minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':100}).x
  z=np.c_[np.ones(4*nval),np.clip((features(val,vascore,ks)-mu)/sd,-10,10)]@w;rv=risks(val[BASE]^(z>0).astype(np.uint8),nval)[:,0]
  return dict(candidates=list(ks),w=w.tolist(),mu=mu.tolist(),sd=sd.tolist(),val_obj=float(obj(rv,rob)),val_mean=float(rv.mean()))
 def choose_evidence(pool,rob=True):
  return min((fit_evidence(ks,rob) for ks in itertools.combinations(pool,2)),key=lambda v:(v['val_obj'],v['val_mean']))
 pools={'Fixed':FIX,'Random mixture':FIX+[k for k in priors if k.startswith('Random mixture')],'Pure expert':FIX+[k for k in priors if k.startswith('Expert')],'Shuffled residual':FIX+[k for k in priors if k.startswith('Shuffled')],'Residual':FIX+list(geninfo)}
 portfolios={k+' robust 3-pass':choose(pool) for k,pool in pools.items()};portfolios['Residual balanced 3-pass']=choose(pools['Residual'],False)
 for k,rob in [('Previous balanced 5-pass',False),('Previous minimax-like 5-pass',True)]:
  a,b,rv=fitrule(FIX,rob);portfolios[k]=dict(val_obj=b,val_mean=float(rv.mean()),candidates=FIX,rule=a.tolist())
 for k in ('Fixed','Random mixture','Pure expert','Shuffled residual','Residual'):portfolios[k+' evidence robust 3-pass']=choose_evidence(pools[k])
 portfolios['Residual evidence balanced 3-pass']=choose_evidence(pools['Residual'],False)
 singles={k+' best 1-pass':min([BASE]+pool,key=lambda a:float(obj(risks(val[a],nval)[:,0],True))) for k,pool in pools.items()}
 print('SELECT',d,seed,portfolios,singles,flush=True)
 required=set([BASE]+FIX+['Fixed KL-DRO','Fixed reach-KL+excess','Fixed entropy weighted']+list(singles.values()))
 for z in portfolios.values():required.update(z['candidates'])
 groups=[];mix=[]
 def evaluate(ds):
  vv={k:decode(ds,k,priors.get(k)) for k in sorted(required)};v={k:a[0] for k,a in vv.items()};score={k:a[2] for k,a in vv.items()};res={k:v[k] for k in [BASE]+FIX+['Fixed KL-DRO','Fixed reach-KL+excess','Fixed entropy weighted']}
  for k,z in portfolios.items():
   if 'w' in z:
    x=features(v,score,z['candidates']);x=np.c_[np.ones(len(x)),np.clip((x-np.asarray(z['mu']))/np.asarray(z['sd']),-10,10)];res[k]=v[BASE]^((x@np.asarray(z['w']))>0).astype(np.uint8)
   else:res[k]=v[BASE]^np.asarray(z['rule'],np.uint8)[sig(v,z['candidates'])]
  for k,j in singles.items():res[k]=v[j]
  return [{k:int(v[i]) for k,v in res.items()} for i in range(len(ds))]
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
 def save():out.write_text(json.dumps(dict(d=d,seed=seed,nfit=nfit,nval=nval,ntest=ntest,nmix=nmix,p=p,r=r,rt=rt,proposal_info=geninfo,portfolios=portfolios,singles=singles,prior_tables={k:v.tolist() for k,v in priors.items()},train_group_LER={k:risks(v,nfit)[:,0].tolist() for k,v in train.items()},val_group_LER={k:risks(v,nval)[:,0].tolist() for k,v in val.items()},groups=groups,mixed=mix,seconds=time.monotonic()-t)))
 rng=np.random.default_rng(seed+900000)
 for g in range(4):
  groups.append(evaluate([draw(rng,test_rates,np.full(len(tiles),g)) for _ in range(ntest)]));save();print('TEST',d,seed,g,round(time.monotonic()-t,1),flush=True)
 mix.extend(evaluate([draw(rng,test_rates,rng.choice(4,len(tiles),p=[.45,.50,.03,.02])) for _ in range(nmix)]));save();print('DONE',d,seed,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--d',type=int,required=True);a.add_argument('--seed',type=int,required=True);a.add_argument('--nfit',type=int,default=150);a.add_argument('--nval',type=int,default=100);a.add_argument('--ntest',type=int,default=250);a.add_argument('--nmix',type=int,default=250);a.add_argument('--p',type=float,default=.08);a.add_argument('--r',type=float,default=.07);a.add_argument('--rt',type=float,default=.079);a.add_argument('--out',required=True);x=a.parse_args();run(x.d,x.seed,x.nfit,x.nval,x.ntest,x.nmix,x.p,x.r,x.rt,x.out)
