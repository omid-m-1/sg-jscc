"""Differentiable parity-locked BP + joint-block logical parity training.
The final hard correction uses the same fast parity-preserving BP/forest repair.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys,argparse,time,csv,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from neural_joint import Features,Model,BITS,PAR

torch.set_num_threads(1)
class Unrolled:
 def __init__(self,feat,iters):
  c=feat.c;self.c=c;self.iters=iters;self.n=c.n;self.nb=len(feat.blocks);self.blocks=torch.tensor(feat.blocks);self.single=torch.tensor(np.setdiff1d(np.arange(c.n),feat.blocks.ravel()));self.inside=torch.tensor(feat.inside);self.bits=torch.tensor(BITS);self.par=torch.tensor(PAR);self.llr=float(np.log((1-feat.p)/feat.p));inside=set(feat.inside.tolist());ev=[];ec=[];oth=[]
  for j,qs in enumerate(c.xchecks):
   if j in inside:continue
   start=len(ev);ev.extend(qs);ec.extend([j]*len(qs));oth.extend([[start+h for h in range(len(qs)) if h!=i] for i in range(len(qs))])
  E=len(ev);self.ev=torch.tensor(ev);self.ec=torch.tensor(ec);self.oth=torch.tensor([r+[E]*(3-len(r)) for r in oth]);self.E=E
  # A column is a representative of logical X (Z-error parity). Verify against all Z stabilizers.
  fac=np.full(c.n,-1,int);bit=np.zeros(c.n,int)
  for j,qs in enumerate(feat.blocks):fac[qs]=j;bit[qs]=1<<np.arange(4)
  fac[self.single.numpy()]=np.arange(len(self.single))+self.nb;bit[self.single.numpy()]=1
  # Joint parity expectation by block. All vertical representatives carry the same logical observable up to X stabilizers.
  factors=[];masks=[];vlist=[]
  for j in range(c.d):
   col=np.arange(j,c.n,c.d);L=set(col);assert all(len(L.intersection(z))%2==0 for z in c.zchecks);assert len(L.intersection(c.logical_z))%2==1
   u={}
   for v in col:u[fac[v]]=u.get(fac[v],0)^bit[v]
   factors.append(list(u));masks.append(list(u.values()));vlist.append(col)
  mx=max(map(len,factors));ids=[];mask=[];valid=[]
  for f,m in zip(factors,masks):ids.append(f+[0]*(mx-len(f)));mask.append(m+[0]*(mx-len(m)));valid.append([True]*len(f)+[False]*(mx-len(f)))
  self.ids=torch.tensor(ids);self.valid=torch.tensor(valid);mask=np.array(mask);self.chars=torch.tensor(1-2*((BITS.astype(int)[None,None,:,:]*((mask[:,:,None,None]>>np.arange(4))&1)).sum(-1)%2),dtype=torch.float32);self.cols=torch.tensor(np.array(vlist))
 def __call__(self,lp,s):
  B=lp.shape[0];r=lp.new_zeros(B,self.E);mask=self.par[None,None,:]!=s[:,self.inside,None];bit=self.bits.bool();
  def agg_fn(r):return lp.new_zeros(B,self.n).index_add(1,self.ev,r)
  def patterns(agg):return (lp-agg[:,self.blocks]@self.bits.T).masked_fill(mask,-1e8)
  for step in range(self.iters):
   agg=agg_fn(r);z=patterns(agg);zz=z[:,:,:,None]+agg[:,self.blocks][:,:,None,:]*self.bits[None,None,:,:];v0=zz.masked_fill(bit[None,None,:,:],-1e8).amax(2);v1=zz.masked_fill(~bit[None,None,:,:],-1e8).amax(2);out=lp.new_full((B,self.n),self.llr);out[:,self.blocks.flatten()]=(v0-v1).reshape(B,-1);msg=out[:,self.ev]+agg[:,self.ev]-r;other=F.pad(msg,(0,1),value=100.)[:,self.oth];r=.35*r+.65*.85*(1-2*s[:,self.ec].float())*torch.prod(torch.where(other>=0,1.,-1.),dim=2)*other.abs().amin(2)
  agg=agg_fn(r);z=patterns(agg);bp=z.softmax(-1);sing=torch.sigmoid(-(agg[:,self.single]+self.llr));bitprob=lp.new_zeros(B,self.n);bitprob[:,self.blocks.flatten()]=(bp@self.bits).reshape(B,-1);bitprob[:,self.single]=sing
  return z,bp,sing,bitprob
 def logical_loss(self,bp,sing,bitprob,e,joint):
  if joint:
   # Singleton factors padded with 14 zeros. All padded contributions are identity.
   v=torch.cat([bp,F.pad(torch.stack([1-sing,sing],dim=-1),(0,14))],dim=1);ex=(v[:,self.ids,:]*self.chars[None]).sum(-1);ex=torch.where(self.valid[None],ex,1.);gap=ex.prod(-1)
  else:gap=(1-2*bitprob[:,self.cols]).prod(-1)
  label=(e[:,self.cols].sum(-1)%2).float();correct=.5*(1+(1-2*label)*gap);return -correct.clamp_min(1e-6).log().mean()

def data(a,seed,n):
 rng=np.random.default_rng(seed);out=[]
 for d in a.train_distances:
  feat=Features(d,a.p,a.r);xs=[];bs=[];ss=[];es=[]
  for i in range(n):
   pi=rng.dirichlet(np.ones(4)*(.45 if i%2 else 1.5));cond=['global','spatial','persistent'][i%3];rate=a.r if i%4 else max(0,a.r-.015*rng.random());e,s,g=feat.sample(rng,pi,cond,rate,rho=rng.uniform(.2,.95));x,b,*_=feat.evidence(s);xs.append(x);bs.append(b);ss.append(s);es.append(e)
  out.append((feat,Unrolled(feat,a.iters),*[torch.from_numpy(np.array(v)) for v in (xs,bs,ss,es)]))
 return out

def train(a):
 root=Path(a.out);root.mkdir(parents=True,exist_ok=True);tr=data(a,a.seed,a.train_shots);va=data(a,a.seed+1000003,a.val_shots);records=[];print('frames',sum(len(x[2]) for x in tr),flush=True)
 kinds=[('joint','bit'),('joint','jointlogical'),('joint','indlogical'),('add','jointlogical'),('add','bit')]
 if a.only:kinds=[(k,l) for k,l in kinds if 'unrolled_'+k+'_'+l in a.only]
 if not kinds:raise ValueError('no selected models')
 for kind,lossname in kinds:
  name='unrolled_'+kind+'_'+lossname;torch.manual_seed(a.seed);net=Model(tr[0][2].shape[-1],a.width,kind)
  if a.init:
   state=torch.load(Path(a.init)/f'{kind}_pattern.pt',map_location='cpu',weights_only=True);net.load_state_dict(state['state'])
  opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.0005);best=float('inf');state=None
  def loss(batch,idx):
   feat,bp,x,b,s,e=batch;x,b,s,e=x[idx],b[idx],s[idx].long(),e[idx].long();N,B,_=x.shape;pa=s[:,bp.inside];y=(e[:,bp.blocks]*torch.tensor([1,2,4,8])).sum(-1);lp=net(x.reshape(-1,x.shape[-1]),b.reshape(-1,16),pa.reshape(-1)).reshape(N,B,16);z,p,sing,bitprob=bp(lp,s);bl=F.binary_cross_entropy(bitprob.clamp(1e-6,1-1e-6),e.float());pl=F.cross_entropy(z.reshape(-1,16),y.reshape(-1));local=F.cross_entropy(lp.reshape(-1,16),y.reshape(-1));jl=bp.logical_loss(p,sing,bitprob,e,True);il=bp.logical_loss(p,sing,bitprob,e,False)
   # Identical base objective for every arm. Only logical parity loss changes.
   v=bl+.25*pl+.1*local
   if lossname=='jointlogical':v=v+a.logical_weight*jl
   elif lossname=='indlogical':v=v+a.logical_weight*il
   return v,torch.stack([bl,pl,local,jl,il])
  for ep in range(a.epochs):
   net.train();res=[];jobs=[]
   for i,bat in enumerate(tr):jobs.extend([(i,ix) for ix in torch.randperm(len(bat[2])).split(a.batch)])
   for j in torch.randperm(len(jobs)):
    k,idx=jobs[j];v,_=loss(tr[k],idx);opt.zero_grad();v.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step();res.append(float(v.detach()))
   net.eval();rr=[]
   with torch.no_grad():
    for bat in va:
     for ix in torch.arange(len(bat[2])).split(a.batch):_,r=loss(bat,ix);rr.append(r.numpy())
   rr=np.array(rr).mean(0);print(name,ep,np.round(rr,5),flush=True);records.append(dict(model=name,epoch=ep,train_loss=np.mean(res),bit=rr[0],pattern=rr[1],local=rr[2],joint_logical=rr[3],ind_logical=rr[4]));criterion=float(rr[0]+.25*rr[1]+.1*rr[2]+(a.logical_weight*rr[3] if lossname=='jointlogical' else a.logical_weight*rr[4] if lossname=='indlogical' else 0))
   if criterion<best:best=criterion;state={k:v.detach().clone() for k,v in net.state_dict().items()}
  torch.save({'kind':kind,'width':a.width,'nin':tr[0][2].shape[-1],'state':state,'train_seed':a.seed,'p':a.p,'r':a.r,'train_distances':a.train_distances,'train_shots':a.train_shots,'iters':a.iters,'lossname':lossname},root/(name+'.pt'))
 with open(root/'training.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--only',nargs='+');p.add_argument('--init');p.add_argument('--seed',type=int,default=11501);p.add_argument('--train-distances',nargs='+',type=int,default=[3,7,15,19]);p.add_argument('--p',type=float,default=.1);p.add_argument('--r',type=float,default=.095);p.add_argument('--train-shots',type=int,default=200);p.add_argument('--val-shots',type=int,default=40);p.add_argument('--width',type=int,default=32);p.add_argument('--iters',type=int,default=12);p.add_argument('--epochs',type=int,default=4);p.add_argument('--batch',type=int,default=16);p.add_argument('--lr',type=float,default=.0007);p.add_argument('--logical-weight',type=float,default=.5);train(p.parse_args())
