"""Neural orbit-energy learning (NOEL): differentiable partial logical-coset contraction.
A compact shared MLP modifies local correlated-error log potentials. Train with
logical labels on a fixed union of disjoint affine subspaces. Compare sum vs
max reductions on exactly the same subspaces, and remove interaction residuals.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys,argparse,json,csv,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from neural_joint import Features,Model
from decoder import Q,PI
from scipy.special import logsumexp

def imports(legacy):
 sys.path.insert(0,str(Path(legacy).resolve()/'source'))
 from fast_quotient import FastQuotient
 from stripe_joint import Stripe,conditional_mass_map
 from union_coset import UnionCoset,allmass,allmass_map,correction_for_label
 return FastQuotient,Stripe,UnionCoset,allmass,allmass_map,correction_for_label

class OrbitData:
 def __init__(self,d,p,r,legacy):
  fq,Stripe,UC,self.allmass,self.allmap,self.recover=imports(legacy);self.feat=Features(d,p,r);f=self.feat;self.c=f.c;self.group=np.log(np.maximum(f.M[:,f.ty],1e-15)).astype(np.float64);self.fq=fq(self.c,f.blocks,p,12);self.uc=UC(Stripe(self.c,f.blocks,p,f.M.mean(0)[f.ty]),self.group);self.st=self.uc.st;self.nb=len(f.blocks);self.logextra=self.st.lp[self.nb:];self.d=d
  ptr,fs,ix,jx,ma,mb,ml,ks=self.st.args;K=int(max(ks[::2]));R=len(ks)//2;ids=[];fids=[];masks=[];valid=[]
  for i,r0 in enumerate(range(0,d-1,2)):
   valid.append(np.arange(K)<ks[r0]);
   for j in range(ptr[r0],ptr[r0+1]):
    fids.append(fs[j]);ids.append(i*K+ix[j]);masks.append([[(int(ma[j]) if a else 0)^(int(mb[j]) if b else 0)^(int(ml[j]) if l else 0) for a in (0,1) for b in (0,1)] for l in (0,1)])
  self.fids=torch.tensor(fids);self.ids=torch.tensor(ids);self.masks=torch.tensor(masks).reshape(-1,2,2,2);self.K=K;self.R=R;self.valid=torch.tensor(np.array(valid));self.lastf=torch.tensor(self.st.last[0]);self.lastm=torch.tensor(self.st.last[1]);self.extra=torch.tensor(self.logextra,dtype=torch.float32)
 def candidate(self,s,base,glob,k):
  h=self.fq.one(s,self.group[k],self.group,0);x=self.fq.one(s,np.log(np.maximum(base,1e-15)).astype(float),self.group,0);return np.stack([h,x])
 def build(self,s):
  x,b,pa,post,pi,glob,k=self.feat.evidence(s);cc=self.candidate(s,b,glob,k);valid=np.array([True,self.uc.key(cc[0])!=self.uc.key(cc[1])]);pats=np.stack([self.uc.pattern(q) for q in cc]);ls=self.c.logical_label(cc).astype(np.int64)
  # For local scope use independent joint block marginals of the selected mixture.
  # Global scope retains four coherent laws. Do not give the decoder actual target mixture.
  if glob:bank=self.group.copy()
  else:bank=np.broadcast_to(np.log(np.maximum(np.einsum('k,kba->ba',pi,self.feat.M[:,self.feat.ty]),1e-15)),self.group.shape).copy()
  return x,b,pa,bank.astype(np.float32),pats,ls,valid,cc
 def mass_torch(self,lp,pats,labels,valid,mode='sum'):
  # lp [batch,regime,block,16]. Candidate count fixed to two; duplicates masked.
  B,G,_,_=lp.shape;C=pats.shape[1];lp=torch.cat([lp,self.extra[None,None].expand(B,G,-1,-1)],dim=2);N=len(self.fids);R=self.R;K=self.K
  i=(pats[:,:,self.fids,None,None,None]^self.masks[None,None]).reshape(B,C,N,8);i=i[:,:,None].expand(-1,-1,G,-1,-1)
  v=torch.gather(lp[:,None,:,self.fids,:].expand(-1,C,-1,-1,-1),-1,i);u=lp.new_zeros(B,C,G,R*K,8).index_add(3,self.ids,v).reshape(B,C,G,R,K,2,2,2)
  # u[..., L,a,b]; each row chain's rightmost state fixed to zero.
  # Padded columns are skipped exactly for any unequal chain length.
  a=lp.new_zeros(B,C,G,R,2,2);started=torch.zeros(R,dtype=torch.bool)
  reduce=lambda x,y:torch.logaddexp(x,y) if mode=='sum' else torch.maximum(x,y)
  for j in range(K-1,-1,-1):
   v=u[:,:,:,:,j];last=~started;z=torch.stack([reduce(v[...,0,0]+a[...,0],v[...,0,1]+a[...,1]),reduce(v[...,1,0]+a[...,0],v[...,1,1]+a[...,1])],dim=-1);z=torch.where(last[None,None,None,:,None,None],v[...,0],z);a=torch.where(self.valid[:,j][None,None,None,:,None,None],z,a);started=started|self.valid[:,j]
  row=reduce(a[...,0],a[...,1]);mass=lp.new_zeros(B,C,G,2);mass[...,1]=-1e8
  for j in range(R):
   x,y=mass[...,0],mass[...,1];r0,r1=row[:,:,:,j,0],row[:,:,:,j,1];mass=torch.stack([reduce(x+r0,y+r1),reduce(x+r1,y+r0)],-1)
  z=pats[:,:,self.lastf];zz=lp[:,None,:,self.lastf,:].expand(-1,C,-1,-1,-1);m0=zz.gather(-1,z[:,:,None,:,None].expand(-1,-1,G,-1,-1)).squeeze(-1).sum(-1);m1=zz.gather(-1,(z^self.lastm)[:,:,None,:,None].expand(-1,-1,G,-1,-1)).squeeze(-1).sum(-1);x,y=mass[...,0],mass[...,1];mass=torch.stack([reduce(x+m0,y+m1),reduce(x+m1,y+m0)],-1)
  mass=torch.where(labels[:,:,None,None].bool(),mass.flip(-1),mass).masked_fill(~valid[:,:,None,None],-1e8)
  # For max control maximize over orbit candidates and regimes; sum control marginalizes all.
  return torch.logsumexp(mass,dim=(1,2)) if mode=='sum' else mass.amax((1,2))
 def residual(self,net,x):
  v=net.head(net.trunk(x));return v@net.walsh[:,:v.shape[-1]].T
 def mass_numpy(self,bank,pat,labels,valid,delta=None,mode='sum'):
  if delta is not None:bank=bank+delta[None]
  table=np.concatenate([bank.astype(float),np.broadcast_to(self.logextra,(len(bank),*self.logextra.shape))],axis=1);pat=pat[valid];labels=labels[valid]
  if mode=='sum':return logsumexp(self.allmass(pat,labels,table,self.st.args,self.st.last),axis=(0,1))
  return self.allmap(pat,labels,table,self.st.args,self.st.last)[1].max((0,1))

def dataset(a,seed,n):
 rng=np.random.default_rng(seed);out=[]
 for d in a.train_distances:
  o=OrbitData(d,a.p,a.r,a.legacy);vv=[]
  for i in range(n):
   pi=rng.dirichlet(np.ones(4)*(.45 if i%2 else 1.5));condition=['global','spatial','persistent'][i%3];rt=a.r if i%4 else max(0,a.r-.015*rng.random());e,s,g=o.feat.sample(rng,pi,condition,rt,rho=rng.uniform(.2,.95));x,b,pa,bank,pats,labels,valid,cc=o.build(s);vv.append((x,b,pa,bank,pats,labels,valid,int(o.c.logical_label(e))))
  tensors=tuple(torch.from_numpy(np.array([v[j] for v in vv])) for j in range(len(vv[0])));out.append((o,tensors));
  # Verify differentiable sum and max values against the existing exact implementation.
  x,b,pa,bank,pat,labels,valid,y=[v[:2] for v in tensors]
  for mode in ('sum','max'):
   t=o.mass_torch(bank,pat,labels,valid,mode).numpy();ref=np.array([o.mass_numpy(bank[j].numpy(),pat[j].numpy(),labels[j].numpy(),valid[j].numpy(),mode=mode) for j in range(len(x))]);assert np.allclose(t,ref,atol=1e-3,rtol=1e-5),(d,mode,t,ref)
 return out

def train(a):
 root=Path(a.out);root.mkdir(parents=True,exist_ok=True);tr=dataset(a,a.seed,a.train_shots);va=dataset(a,a.seed+1000003,a.val_shots);records=[];print('training frames',sum(len(v[0]) for _,v in tr),'validation',sum(len(v[0]) for _,v in va),flush=True)
 for kind,mode in [('joint','sum'),('add','sum'),('joint','max')]:
  name='orbit_'+kind+'_'+mode;torch.manual_seed(a.seed);net=Model(tr[0][1][0].shape[-1],a.width,kind);opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.0005);best=float('inf');state=None
  def calc(o,v,ix):
   x,b,pa,bank,pat,labels,valid,y=[t[ix] for t in v];delta=o.residual(net,x);z=o.mass_torch(bank+delta[:,None],pat,labels,valid,mode);loss=F.cross_entropy(z,y)+a.penalty*delta.square().mean();return loss,z,y
  for ep in range(a.epochs):
   jobs=[];net.train();rr=[]
   for j,(o,v) in enumerate(tr):jobs.extend((j,ix) for ix in torch.randperm(len(v[0])).split(a.batch))
   for j in torch.randperm(len(jobs)):
    k,ix=jobs[j];o,v=tr[k];loss,z,y=calc(o,v,ix);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();rr.append(float(loss.detach()))
   net.eval();ll=[];fa=[];nn=0
   with torch.no_grad():
    for o,v in va:
     for ix in torch.arange(len(v[0])).split(a.batch):loss,z,y=calc(o,v,ix);ll.append(float(F.cross_entropy(z,y))*len(ix));fa.append(int((z.argmax(1)!=y).sum()));nn+=len(ix)
   loss=sum(ll)/nn;acc=sum(fa)/nn;print(name,ep,round(loss,5),round(acc,5),flush=True);records.append(dict(model=name,epoch=ep,train_loss=np.mean(rr),val_nll=loss,val_ler=acc));
   if loss<best:best=loss;state={k:v.detach().clone() for k,v in net.state_dict().items()}
  torch.save({'kind':kind,'width':a.width,'nin':tr[0][1][0].shape[-1],'state':state,'train_seed':a.seed,'p':a.p,'r':a.r,'train_distances':a.train_distances,'train_shots':a.train_shots,'mode':mode},root/(name+'.pt'))
 with open(root/'training.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--legacy',default='legacy');p.add_argument('--seed',type=int,default=12501);p.add_argument('--p',type=float,default=.1);p.add_argument('--r',type=float,default=.095);p.add_argument('--train-distances',nargs='+',type=int,default=[3,7,15,19]);p.add_argument('--train-shots',type=int,default=300);p.add_argument('--val-shots',type=int,default=75);p.add_argument('--width',type=int,default=32);p.add_argument('--epochs',type=int,default=6);p.add_argument('--batch',type=int,default=16);p.add_argument('--lr',type=float,default=.001);p.add_argument('--penalty',type=float,default=.003);train(p.parse_args())
