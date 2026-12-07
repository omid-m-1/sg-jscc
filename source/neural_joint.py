"""Trainable parity-conditioned joint potentials. No target labels in inference.
Physics-derived mixture prior + context-dependent Walsh interaction residuals.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import sys, argparse, json, csv, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax
from decoder import geometry,tables,PI,Q
from noise import laws,plaquettes
from local_latent import physical_tile
from coherence import PatchChain
from surface import SurfaceCode

torch.set_num_threads(1)
BITS=((np.arange(16)[:,None]>>np.arange(4))&1).astype(np.float32)
PAR=BITS.sum(1).astype(int)%2
# 4 first-order terms, 6 pairwise, 4 triple, 1 four-way.
MASKS=np.array([1,2,4,8,3,5,9,6,10,12,7,11,13,14,15])
WALSH=(1-2*((BITS.astype(int) @ ((MASKS[:,None]>>np.arange(4))&1).T)%2)).astype(np.float32)

class Features:
 def __init__(self,d,p,r):
  self.c=SurfaceCode(d);self.d=d;self.p=p;self.r=r;self.tiles,self.blocks,self.ty=geometry(self.c);self.M=tables(p,r)[0].astype(np.float32);self.P=physical_tile(p,r);self.patch=PatchChain(self.c,self.tiles,self.P)
  # Source-only generic prior bank; includes no test-specific Q rows.
  self.priors=np.vstack([PI,np.ones(4)/4,np.eye(4)*.70+.075,np.eye(4)*.90+.025]);self.rhos=np.array([0.]);
  lookup={tuple(sorted(z)):i for i,z in enumerate(self.c.xchecks)}
  self.inside=np.array([lookup[tuple(sorted(b))] for b in self.blocks]);
  # Coordinates of interior X checks; feature extraction uses translation relative to each block.
  coords={}
  for i,z in enumerate(self.c.xchecks):
   if len(z)==4:coords[(min(z)//d,min(z)%d)]=i
  off=[(i,j) for i in range(-3,4) for j in range(-3,4) if (i+j)%2==0 and (i,j)!=(0,0)]
  self.idx=np.array([[coords.get((int(b[0])//d+i,int(b[0])%d+j),self.c.m) for i,j in off] for b in self.blocks])
  self.touch=np.array([[bool(set(b).intersection(self.c.xchecks[j])) if j<self.c.m else False for j in row] for b,row in zip(self.blocks,self.idx)])
  self.rep=1 if d==3 else 4
  self.typeoh=np.eye(4,dtype=np.float32)[self.ty]
 def evidence(self,s):
  ll,gl,rows=self.patch.evaluate(s,self.priors,self.rhos);i=int(ll[:,0].argmax());k=int(gl.argmax());g=bool(gl.max()>=ll[i,0]);pi=self.priors[i]
  if self.d==3:post=pi[None,:];patchpost=post;globalpost=np.ones(4)/4
  else:
   patchpost=self.patch.posterior(rows,pi,0.);globalpost=softmax(gl);post=np.broadcast_to(globalpost,patchpost.shape) if g else patchpost
  # normalized evidence strengths rather than raw extensive log likelihoods
  L=max(1,len(self.tiles));gap=(gl.max()-ll[i,0])/L
  context=np.pad(s.astype(np.float32),(0,1),constant_values=-1)[self.idx];par=s[self.inside].astype(int)
  post=np.repeat(post,self.rep,axis=0);patchpost=np.repeat(patchpost,self.rep,axis=0)
  gp=np.broadcast_to(globalpost,(len(post),4));mi=np.broadcast_to(pi,(len(post),4));sc=np.full((len(post),1),np.clip(gap,-5,5));scope=np.full((len(post),1),float(g))
  x=np.concatenate([context,self.typeoh,par[:,None],patchpost,gp,mi,sc,scope],axis=1).astype(np.float32)
  base=np.einsum('bk,bka->ba',post,self.M[:,self.ty,:].transpose(1,0,2)).astype(np.float32)
  return x,base,par,post,pi,g,k
 def sample(self,rng,pi,condition,rate,family='sparse',rho=.8):
  c=self.c;tiles=self.tiles;p=self.p
  # cache all source laws in a training sampler
  key=(rate,family)
  if not hasattr(self,'cache'):self.cache={}
  if key not in self.cache:self.cache[key]=laws(p,rate,family)[:2]
  pairs,rates=self.cache[key]
  if condition=='global':g=np.full(len(tiles),rng.choice(4,p=pi),int)
  else:
   g=rng.choice(4,len(tiles),p=pi)
   if condition=='persistent' and self.d!=3:
    nt=(self.d-1)//4;g=g.reshape(nt,nt);reuse=rng.random((nt,nt))<rho
    for h in range(1,nt):g[:,h]=np.where(reuse[:,h],g[:,h-1],g[:,h])
    g=g.ravel()
  rr=rates[g];h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);loc=h[:,:16].copy()
  for k,(u,v) in enumerate(pairs):loc[:,u]^=h[:,16+k];loc[:,v]^=h[:,16+k]
  e[tiles]=loc[:,[0,1,4,5]] if self.d==3 else loc
  return e,c.syndrome(e),g

class Model(nn.Module):
 def __init__(self,nin,width=32,kind='joint'):
  super().__init__();self.kind=kind;self.trunk=nn.Sequential(nn.Linear(nin,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU());self.head=nn.Linear(width,16 if kind=='raw' else (4 if kind=='add' else 15));self.register_buffer('walsh',torch.tensor(WALSH));self.register_buffer('bits',torch.tensor(BITS));self.register_buffer('parity',torch.tensor(PAR));nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
 def forward(self,x,base,par):
  v=self.head(self.trunk(x));
  if self.kind=='raw':logit=v
  else:
   w=self.walsh[:,:v.shape[-1]];logit=torch.log(base.clamp_min(1e-12))+v@w.T
  return logit.masked_fill(self.parity[None,:]!=par[:,None],-1e8)

def dataset(a,seed,n):
 rng=np.random.default_rng(seed);xx=[];bb=[];pp=[];yy=[];gg=[];dd=[]
 for d in a.train_distances:
  feat=Features(d,a.p,a.r)
  for i in range(n):
   # training domain draws independent of the held-out nine mixture choices
   pi=rng.dirichlet(np.ones(4)*(.45 if i%2 else 1.5));cond=['global','spatial','persistent'][i%3];rate=a.r if i%4 else max(0,a.r-.015*rng.random());e,s,g=feat.sample(rng,pi,cond,rate,rho=rng.uniform(.2,.95));x,b,pa,post,*_=feat.evidence(s);y=e[feat.blocks]@(1<<np.arange(4));assert np.all(PAR[y]==pa);xx.append(x);bb.append(b);pp.append(pa);yy.append(y);gg.append(np.repeat(g,feat.rep));dd.append(np.full(len(y),i%3))
 return tuple(torch.from_numpy(np.concatenate(v)) for v in (xx,bb,pp,yy,gg,dd))

def train(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);tr=dataset(a,a.seed,a.train_shots);va=dataset(a,a.seed+1000003,a.val_shots);records=[];print('train blocks',len(tr[0]),'validation',len(va[0]),flush=True)
 for kind,lossname in [('raw','pattern'),('add','pattern'),('joint','bit'),('joint','pattern'),('joint','balanced')]:
  key=kind+'_'+lossname;torch.manual_seed(a.seed);net=Model(tr[0].shape[1],a.width,kind);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0005);best=float('inf');state=None
  def loss(l,y,dom):
   ce=F.cross_entropy(l,y,reduction='none');probs=l.softmax(1)@net.bits
   bit=F.binary_cross_entropy(probs.clamp(1e-6,1-1e-6),net.bits[y],reduction='none').mean(1)
   if lossname=='bit':return bit.mean()
   if lossname=='balanced':
    v=torch.stack([ce[dom==j].mean() if torch.any(dom==j) else ce.mean() for j in range(3)]);return .5*ce.mean()+.5*(torch.logsumexp(5*v,0)-np.log(3))/5
   return ce.mean()
  for ep in range(a.epochs):
   net.train();perm=torch.randperm(len(tr[0]));total=0.
   for ix in perm.split(a.batch):
    x,b,pa,y,g,dom=[v[ix] for v in tr];l=net(x,b,pa);v=loss(l,y,dom);opt.zero_grad();v.backward();opt.step();total+=float(v.detach())*len(ix)
   net.eval()
   with torch.no_grad():
    x,b,pa,y,g,dom=va;logits=torch.cat([net(x[i:i+a.batch],b[i:i+a.batch],pa[i:i+a.batch]) for i in range(0,len(x),a.batch)]);ce=float(F.cross_entropy(logits,y));acc=float((logits.argmax(1)==y).float().mean());br=float(F.cross_entropy(torch.log(b.clamp_min(1e-12)).masked_fill(net.parity[None,:]!=pa[:,None],-1e8),y));v=ce if lossname!='bit' else float(F.binary_cross_entropy((logits.softmax(1)@net.bits).clamp(1e-6,1-1e-6),net.bits[y]));records.append(dict(model=key,epoch=ep,train_loss=total/len(tr[0]),val_nll=ce,val_pattern_acc=acc,physics_nll=br));
    if v<best:best=v;state={k:v.detach().clone() for k,v in net.state_dict().items()}
   if ep in (0,a.epochs-1):print(key,ep,'val_nll',round(ce,5),'acc',round(acc,5),'physics',round(br,5),flush=True)
  torch.save({'kind':kind,'width':a.width,'nin':tr[0].shape[1],'state':state,'train_seed':a.seed,'p':a.p,'r':a.r,'train_distances':a.train_distances,'train_shots':a.train_shots},out/(key+'.pt'))
 with open(out/'training.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)

def load_models(path):
 models={}
 for f in sorted(Path(path).glob('*.pt')):
  z=torch.load(f,map_location='cpu',weights_only=True);net=Model(z['nin'],z['width'],z['kind']);net.load_state_dict(z['state']);net.eval();models[f.stem]=net
 if not models:raise ValueError('no checkpoints')
 return models

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=10501);p.add_argument('--train-distances',type=int,nargs='+',default=[7,19,35]);p.add_argument('--p',type=float,default=.1);p.add_argument('--r',type=float,default=.095);p.add_argument('--train-shots',type=int,default=1000);p.add_argument('--val-shots',type=int,default=200);p.add_argument('--width',type=int,default=32);p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch',type=int,default=4096);train(p.parse_args())
