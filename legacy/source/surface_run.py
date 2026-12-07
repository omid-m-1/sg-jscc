"""Real surface-code Z CSS logical decoding with BP+OSD0 and shared neural repair.

NO test labels/priors in training; shared independent physical test data across models.
Research-development screen, not previously selected exact-expert d3/d5 recreation.
"""
import argparse,json,time,hashlib,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from surface import SurfaceCode
from bp_osd import BP_OSD0
from scipy.optimize import minimize
PI0=np.array([.03,.84,.09,.04]);TEST=np.array([.87,.06,.04,.03])

class SurfaceNoise:
 def __init__(self,code,p=.10,r=.085,density=.20,swap_primary=False):
  self.code=code;self.p=p;self.r=r
  assert 0<r<=p<.5
  d=code.d
  edges=[(u,u+1) for u in range(d*d) if u%d<d-1]+[(u,u+d) for u in range(d*(d-1))]
  def classify(edge):
   u,v=edge;row=u//d;col=u%d;vertical=v-u==d
   return row,col,vertical
  target=max(2,int(round(density*code.n)))
  banks=[]
  for k in range(4):
   def score(edge):
    row,col,vert=classify(edge)
    if k==0:orient=vert;loc=abs(col-(d-1)/2)
    elif k==1:orient=not vert;loc=abs(row-(d-1)/2)
    elif k==2:orient=(vert if col<d//2 else not vert);loc=abs(row-col)
    else:orient=(not vert if col<d//2 else vert);loc=abs(row+col-(d-1))
    # Favor the requested H-only/V-only/mixed pattern with controlled spatial variation.
    return (-int(orient),loc,(row*13+col*37+k*11)%d,row,col)
   used=set();chosen=[]
   for edge in sorted(edges,key=score):
    u,v=edge
    if u not in used and v not in used:
     chosen.append((u,v));used.update((u,v))
    if len(chosen)==target:break
   assert len(chosen)==target,(d,k,len(chosen),target)
   banks.append(tuple(sorted(chosen)))
  assert len(set(banks))==4,(d,banks)
  if swap_primary:banks[0],banks[1]=banks[1],banks[0]
  self.banks=banks
  self.singles=[];self.partner=[];self.U=np.empty((code.m,4))
  for k,pairs in enumerate(banks):
   t=np.full(code.n,p)
   for u,v in pairs:t[u]=t[v]=(p-r)/(1-2*r)
   self.singles.append(t)
   partner=np.full(code.n,-1,dtype=np.int32)
   char=np.fromiter((float(np.prod(1-2*t[qs])) for qs in code.check_vars),dtype=np.float64,count=code.m)
   factor=1-2*r
   for u,v in pairs:
    partner[u]=v;partner[v]=u
    checks=set(map(int,code.column_checks[u]))^set(map(int,code.column_checks[v]))
    for a in checks:char[a]*=factor
   self.partner.append(partner)
   self.U[:,k]=(1-char)*.5
  self.digest=hashlib.sha256(repr(dict(d=d,p=p,r=r,banks=banks)).encode()).hexdigest()
 def sample(self,groups,rng):
  groups=np.asarray(groups,dtype=np.int8);out=np.zeros((len(groups),self.code.n),np.uint8)
  for k in range(4):
   ids=np.flatnonzero(groups==k);cnt=len(ids)
   if cnt==0:continue
   e=(rng.random((cnt,self.code.n))<self.singles[k]).astype(np.uint8)
   for u,v in self.banks[k]:
    j=(rng.random(cnt)<self.r).astype(np.uint8);e[:,u]^=j;e[:,v]^=j
   out[ids]=e
  return out

def geometry(noise):
 code=noise.code;U=noise.U
 pairs=set()
 for q in code.column_checks:
  for i,a in enumerate(q):
   for b in q[i+1:]:pairs.add(tuple(sorted((int(a),int(b)))))
 pairs=sorted(pairs);Q=np.empty((len(pairs),4,4))
 checks=[set(z.tolist()) for z in code.check_vars]
 for k,bank in enumerate(noise.banks):
  for e,(a,b) in enumerate(pairs):
   S=checks[a]^checks[b];char=float(np.prod(1-2*noise.singles[k][list(S)]))
   for u in S:
    j=int(noise.partner[k][u])
    if j>=0 and j not in S:char*=1-2*noise.r
   ca=1-2*U[a,k];cb=1-2*U[b,k]
   Q[e,:,k]=[(1+ca+cb+char)/4,(1+ca-cb-char)/4,(1-ca+cb-char)/4,(1-ca-cb+char)/4]
 assert np.allclose(Q.sum(axis=1),1)
 return U,Q

def diver(x,kind,U,Q):
 x=np.asarray(x,float)
 if kind.startswith('kl'):return np.sum(x*np.log(np.maximum(x,1e-14)/PI0))
 a=np.clip(U@x,1e-12,1-1e-12);b=np.clip(U@PI0,1e-12,1-1e-12)
 u=np.mean(a*np.log(a/b)+(1-a)*np.log((1-a)/(1-b)))
 if kind.startswith('sr'):return u
 a=np.clip(np.einsum('eck,k->ec',Q,x),1e-14,1);b=np.clip(np.einsum('eck,k->ec',Q,PI0),1e-14,1)
 return .5*u+.5*np.mean(np.sum(a*np.log(a/b),axis=1))

class Adv:
 def __init__(self,U,Q,rare_anchor=.455):
  self.U,self.Q=U,Q
  x=PI0.copy();x[0]=rare_anchor;x[1:]*=(1-rare_anchor)/(1-PI0[0])
  self.radius={'kl':.12,'kl_matched':diver(x,'kl',U,Q),'sr':diver(x,'sr',U,Q),'adj':diver(x,'adj',U,Q)}
 def weights(self,risks,kind):
  if kind=='erm':return PI0.copy()
  kind_geo='kl' if kind.startswith('kl') else kind
  radius=self.radius[kind]
  if radius<1e-10: # if no response differences: all simplex mixtures allowed
   q=np.zeros(4);q[int(np.argmax(risks))]=1.;return q
  con=[{'type':'eq','fun':lambda v:v.sum()-1},
       {'type':'ineq','fun':lambda v:radius-diver(v,kind_geo,self.U,self.Q)}]
  sol=minimize(lambda v:-v@risks,PI0,bounds=[(0,1)]*4,constraints=con,method='SLSQP',options={'maxiter':140,'ftol':1e-9})
  if not np.isfinite(sol.x).all() or abs(sol.x.sum()-1)>1e-5 or diver(sol.x,kind_geo,self.U,self.Q)>radius+1e-5:raise RuntimeError(f'failed {kind} {sol.message}')
  return sol.x

def environments(rng,n,pi,alpha=.95,rounds=14):
 P=alpha*np.eye(4)+(1-alpha)*np.array(pi)[None,:]
 groups=np.zeros((n,rounds),dtype=np.uint8)
 groups[:,0]=rng.choice(4,size=n,p=pi)
 for j in range(1,rounds):groups[:,j]=(rng.random(n)[:,None]>P[groups[:,j-1]].cumsum(axis=1)).sum(axis=1)
 return groups

def get_data(code,noise,decoder,episodes,seed,pi,alpha=.95,rounds=14,history=4):
 rng=np.random.default_rng(seed);g=environments(rng,episodes,pi,alpha,rounds)
 errors=noise.sample(g.flatten(),rng);s=code.syndrome(errors).reshape(episodes,rounds,code.m)
 errors=errors.reshape(episodes,rounds,code.n)
 X=[];Y=[];G=[];F0=[];BP=[]
 prev=np.zeros((episodes,history-1,code.m),dtype=np.uint8)
 for j in range(rounds):
  if j:
   prev[:,:-1]=prev[:,1:];prev[:,-1]=s[:,j-1]
  for i in range(episodes):
   synd=s[i,j];e=errors[i,j]
   corr,post,info=decoder.decode(synd)
   assert np.array_equal(code.syndrome(corr),synd)
   label=int(code.logical_label(corr^e))
   # 2*s, fixed BP log-odds posterior, physical correction, past-syndrome mean.
   feat=np.concatenate((2*synd.astype(np.float32)-1,
      np.clip(post.astype(np.float32)/7,-2,2),2*corr.astype(np.float32)-1,
      2*prev[i].mean(0).astype(np.float32)-1))
   X.append(feat);Y.append(label);G.append(g[i,j]);F0.append(label);BP.append(info['osd'])
 return dict(X=np.asarray(X,np.float32),Y=np.asarray(Y,np.float32).reshape(-1,1),G=np.asarray(G,int),fail=np.asarray(F0,np.uint8),osd=np.mean(BP), nseq=episodes)

class Neural(torch.nn.Module):
 def __init__(self,dim,width=96):
  super().__init__();self.net=torch.nn.Sequential(torch.nn.Linear(dim,width),torch.nn.ReLU(),torch.nn.Linear(width,width),torch.nn.ReLU(),torch.nn.Linear(width,1))
  torch.nn.init.zeros_(self.net[-1].weight);torch.nn.init.constant_(self.net[-1].bias,-2.0)
 def forward(self,x):return self.net(x)

def train(method,tr,val,adv,seed,epochs=16,steps=10,batch=192,lr=.001,positive_weight=1.0,calibration='bce'):
 torch.manual_seed(seed+404);rng=np.random.default_rng(seed+833)
 model=Neural(tr['X'].shape[1]);optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
 tx=torch.from_numpy(tr['X']);ty=torch.from_numpy(tr['Y']);vx=torch.from_numpy(val['X']);vy=torch.from_numpy(val['Y'])
 groups=[np.flatnonzero(tr['G']==k) for k in range(4)]
 assert min(len(z) for z in groups)>10
 best=1e9;weights=None;history=[]
 for ep in range(epochs):
  model.eval()
  with torch.inference_mode():
   risks=[float(F.binary_cross_entropy_with_logits(model(tx[ids]),ty[ids],pos_weight=torch.tensor(positive_weight))) for ids in groups]
  q=adv.weights(np.asarray(risks),method)
  model.train()
  for step in range(steps):
   optim.zero_grad();objs=[]
   for ids in groups:
    ii=rng.choice(ids,size=batch//4,replace=True)
    bce=F.binary_cross_entropy_with_logits(model(tx[ii]),ty[ii],pos_weight=torch.tensor(positive_weight))
    objs.append(bce)
   obj=sum(float(q[k])*objs[k] for k in range(4));obj.backward();optim.step()
  model.eval()
  with torch.inference_mode():
   out=model(vx).sigmoid().numpy().flatten();y=val['Y'].flatten()
   score=float(F.binary_cross_entropy_with_logits(model(vx),vy))
   # validation is strictly source-side; choose same criterion for all variants
   if score<best:best=score;weights={k:v.detach().clone() for k,v in model.state_dict().items()}
  history.append(dict(epoch=ep,source_bce=score,q=q.tolist()))
 model.load_state_dict(weights)
 return model,history,best

def decision(model,te,threshold=.5):
 with torch.inference_mode():scores=model(torch.from_numpy(te['X'])).sigmoid().numpy().flatten()
 y=te['Y'].flatten().astype(np.uint8)
 return dict(ler=float(np.mean((scores>=threshold)!=y)),num=int(np.sum((scores>=threshold)!=y)),size=len(y),flips=int(np.sum(scores>=threshold)),base=float(np.mean(y)))

def main_run(d,seed,p,r,train_episodes=250,val_episodes=100,test_episodes=450,epochs=18,steps=12,bp_iters=24,source_alpha=.95,target_alpha=.98,positive_weight=1.,swap_primary=False,density=.20,out=None):
 t=time.monotonic();torch.set_num_threads(1)
 code=SurfaceCode(d);noise=SurfaceNoise(code,p=p,r=r,swap_primary=swap_primary,density=density)
 decoder=BP_OSD0(code,p=p,iterations=bp_iters)
 tr=get_data(code,noise,decoder,train_episodes,seed*1001+1,PI0,alpha=source_alpha)
 va=get_data(code,noise,decoder,val_episodes,seed*1001+2,PI0,alpha=source_alpha)
 te=get_data(code,noise,decoder,test_episodes,seed*1001+3,TEST,alpha=target_alpha)
 U,Q=geometry(noise);adv=Adv(U,Q)
 res=dict(d=d,seed=seed,p=p,r=r,swap_primary=swap_primary,density=density,noise_hash=noise.digest,
   sizes=dict(train=len(tr['Y']),val=len(va['Y']),test=len(te['Y'])),
   source_environment_counts=np.bincount(tr['G'],minlength=4).tolist(),positive_weight=positive_weight,
   BP_OSD0=dict(ler=float(te['fail'].mean()),num_fail=int(te['fail'].sum()),n=len(te['fail'])),
   ranks=dict(first=int(np.linalg.matrix_rank(np.vstack([U,np.ones((1,4))]))),adj=int(np.linalg.matrix_rank(np.vstack([U,Q.reshape(-1,4),np.ones((1,4))])))),
   radii=adv.radius,methods={})
 for m in ['erm','kl','kl_matched','sr','adj']:
  net,trace,score=train(m,tr,va,adv,seed,epochs=epochs,steps=steps,positive_weight=positive_weight)
  res['methods'][m]=dict(test=decision(net,te),source_val_bce=score,best_ep=int(np.argmin([x['source_bce'] for x in trace])),q=trace[-1]['q'])
 res['seconds']=round(time.monotonic()-t,2)
 if out is not None:Path(out).write_text(json.dumps(res,indent=2))
 return res

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--distances',nargs='+',type=int,default=[3,5]);ap.add_argument('--seeds',nargs='+',type=int,default=[19,31]);ap.add_argument('--p',type=float,default=.10);ap.add_argument('--r',type=float,default=.085);ap.add_argument('--train-episodes',type=int,default=250);ap.add_argument('--val-episodes',type=int,default=100);ap.add_argument('--test-episodes',type=int,default=450);ap.add_argument('--epochs',type=int,default=18);ap.add_argument('--steps',type=int,default=12);ap.add_argument('--bp-iters',type=int,default=24);ap.add_argument('--positive-weight',type=float,default=1.0);ap.add_argument('--density',type=float,default=.20);ap.add_argument('--swap-primary',action='store_true');ap.add_argument('--workers',type=int,default=2);ap.add_argument('--out',required=True)
 args=ap.parse_args();dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
 jobs=[(d,seed,args.p,args.r,args.train_episodes,args.val_episodes,args.test_episodes,args.epochs,args.steps,args.bp_iters,.95,.98,args.positive_weight,args.swap_primary,args.density) for d in args.distances for seed in args.seeds]
 def print_result(r):
  print('DONE',r['d'],r['seed'],'BP',round(100*r['BP_OSD0']['ler'],3),'METHODS',{k:round(100*v['test']['ler'],3) for k,v in r['methods'].items()},'sec',r['seconds'],flush=True)
 if args.workers==1:
  for z in jobs:
   pth=dest/f'd{z[0]}_seed{z[1]}.json';r=main_run(*z,out=pth);print_result(r)
 else:
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(max_workers=args.workers) as pool:
   for z,r in zip(jobs,pool.map(_worker,jobs)):
    (dest/f'd{z[0]}_seed{z[1]}.json').write_text(json.dumps(r,indent=2));print_result(r)

def _worker(z):return main_run(*z)
if __name__=='__main__':main()
