"""Exact first derivative of the original restricted-orbit log odds.
Use tile forward/backward, not full-space ML. Source-only learning.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,time,json,csv,sys
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.nn import functional as F
from numba import njit
from scipy.special import logsumexp
from neural_joint import Model,PAR,WALSH
from neural_completion import Engine,writecsv
from decoder import Q
from noise import plaquettes
from local_latent import all_scores
CH=WALSH[:,:7].astype(np.float64)
IX=np.arange(65536)
PAT=np.stack([((IX[:,None]>>np.array(b))&1)@(1<<np.arange(4)) for b in plaquettes],axis=1)

@njit(cache=True)
def xorstep(a,b):
 return np.array([np.logaddexp(a[0]+b[0],a[1]+b[1]),np.logaddexp(a[0]+b[1],a[1]+b[0])])

@njit(cache=True)
def forwards(pat,prob,types,bp,L,R,lg,nl,nr,nbits):
 B=len(bp)-1;T=len(pat);aa=np.zeros((4,T+1,4));bm=np.full((B,4),-np.inf);band=np.full((B,2),-np.inf)
 for b in range(B):
  lo,hi=bp[b],bp[b+1]
  for m in range(1<<nbits[b]):
   v=np.zeros(4);v[0]=1.;z=0.
   for t in range(lo,hi):
    aa[m,t]=v;nxt=np.zeros(4);base=pat[t]^lg[t,m];tab=prob[types[t]]
    for i in range(nl[t]):
     for j in range(nr[t]):nxt[j]+=v[i]*tab[base^L[t,i]^R[t,j]]
    scale=nxt.sum();z+=np.log(scale);v=nxt/scale
   bm[b,m]=z;k=(m&1)^((m>>1)&1);band[b,k]=np.logaddexp(band[b,k],z)
 pre=np.full((B+1,2),-np.inf);suf=pre.copy();pre[0,0]=0.;suf[B,0]=0.
 for b in range(B):pre[b+1]=xorstep(pre[b],band[b])
 for b in range(B-1,-1,-1):suf[b]=xorstep(band[b],suf[b+1])
 return pre[B],aa,bm,pre,suf

@njit(cache=True)
def derivative(pats,labels,bank,stats,bp,L,R,lg,nl,nr,nbits,types,full,statidx):
 C=len(pats);K=len(bank);N=4*(np.max(full)+1)//4+4 # full is starting block index; corrected below
 N=np.max(full)+4;T=len(types);B=len(bp)-1;ms=np.empty((C,K,2));tot=np.full(2,-np.inf)
 for c in range(C):
  for k in range(K):
   z,_,_,_,_=forwards(pats[c],bank[k],types,bp,L,R,lg,nl,nr,nbits);ms[c,k,0]=z[labels[c]];ms[c,k,1]=z[labels[c]^1]
   for ell in range(2):tot[ell]=np.logaddexp(tot[ell],ms[c,k,ell])
 out=np.zeros((N,7))
 for c in range(C):
  for k in range(K):
   z,aa,bm,pre,suf=forwards(pats[c],bank[k],types,bp,L,R,lg,nl,nr,nbits)
   for b in range(B):
    rest=xorstep(pre[b],suf[b+1]);lo,hi=bp[b],bp[b+1]
    for m in range(1<<nbits[b]):
     par=(m&1)^((m>>1)&1)^labels[c];w=np.exp(bm[b,m]+rest[1^par]-tot[1])-np.exp(bm[b,m]+rest[par]-tot[0]);beta=np.ones(4)
     if abs(w)<1e-16:continue
     for t in range(hi-1,lo-1,-1):
      base=pats[c,t]^lg[t,m];typ=types[t];tab=bank[k,typ];v=aa[m,t];back=np.zeros(4);den=0.
      for i in range(nl[t]):
       for j in range(nr[t]):
        a=base^L[t,i]^R[t,j];f=tab[a]*beta[j];back[i]+=f;den+=v[i]*f
      if full[t]>=0:
       for i in range(nl[t]):
        for j in range(nr[t]):
         a=base^L[t,i]^R[t,j];q=w*v[i]*tab[a]*beta[j]/den
         for h in range(4):
          for h2 in range(7):out[full[t]+h,h2]+=q*stats[k,statidx[typ],a,7*h+h2]
      beta=back/back.sum()
 return tot,out

class Susceptibility:
 def __init__(self,eng):
  self.e=eng;self.o=eng.orb;self.c=eng.c;self.args=self.o.args;types,bp,L,R,lg,nl,nr,nbits=self.args;T=len(types);self.full=np.full(T,-1,np.int64);self.lookup={};self.cache={};self.nb=len(eng.f.blocks)
  loc=np.zeros(self.c.n,np.int64);bit=np.zeros(self.c.n,np.int64);tiles={int(b[0]):4*i for i,b in enumerate(eng.f.tiles)}
  for t,qs in enumerate(self.o.indices):
   real=qs[qs<self.c.n];loc[real]=t;bit[real]=1<<np.arange(len(real));
   if len(real)==16 and self.c.d!=3:self.full[t]=tiles[int(real[0])]
  ints=[[] for _ in range(T)]
  for z in self.c.zchecks:
   if min(z)//self.c.d%2:continue
   z=np.asarray(z);ids=np.unique(loc[z]);
   if len(ids)==1:ints[ids[0]].append(int(np.bitwise_xor.reduce(bit[z])))
  for t in np.flatnonzero(self.full>=0):self.lookup[int(types[t])]=ints[t]
  # Base tables for pure regimes; use existing exact tile implementation.
  from local_latent import TileOrbit,product_bank
  from decoder import tables
  M=tables(eng.f.p,eng.f.r)[0];self.M=M;P=product_bank(M,np.eye(4));self.pure=TileOrbit(self.c,eng.uc,eng.f.p,P,P).bank
  # Unnormalized derivatives for each pure regime, parity-preserving tilt.
  self.statidx=np.full(self.pure.shape[1],-1,np.int64)
  for i,typ in enumerate(self.lookup):self.statidx[typ]=i
  self.dtab={}
  for typ,ms in self.lookup.items():
   D=np.empty((4,65536,28),np.float64)
   for k in range(4):
    p=np.prod(np.stack([M[k,b,PAT[:,b]] for b in range(4)]),axis=0)
    for b in range(4):
     pp=M[k,b];expect=np.stack([(pp[PAR==v,None]*CH[PAR==v]).sum(0)/pp[PAR==v].sum() for v in (0,1)]);D[k,:,b*7:(b+1)*7]=p[:,None]*(CH[PAT[:,b]]-expect[PAR[PAT[:,b]]])
    for m in ms:D[k]+=D[k,IX^m]
   self.dtab[typ]=D
 def get(self,glob,pi):
  key=('global',) if glob else tuple(pi)
  if key in self.cache:return self.cache[key]
  if glob:
   bank=self.pure;stat=np.zeros((len(bank),len(self.lookup),65536,28),np.float32)
   for typ,D in self.dtab.items():stat[:,self.statidx[typ]]=(D/np.maximum(bank[:,typ,:,None],1e-300)).astype(np.float32)
  else:
   bank=self.o.bank[self.e.prioridx[tuple(pi)]:self.e.prioridx[tuple(pi)]+1];stat=np.zeros((len(bank),len(self.lookup),65536,28),np.float32)
   for typ,D in self.dtab.items():stat[0,self.statidx[typ]]=(np.einsum('k,kab->ab',pi,D)/np.maximum(bank[0,typ,:,None],1e-300)).astype(np.float32)
  # Cache only most recent local prior plus global bank to bound RAM.
  self.cache={k:v for k,v in self.cache.items() if k==('global',)};self.cache[key]=(bank,stat);return bank,stat
 def grad(self,cc,glob,pi):
  eng=self.e;lab=self.c.logical_label(cc).astype(np.int64);pt=np.pad(cc,((0,0),(0,1)))[:,self.o.indices]@self.o.mask;p=np.stack([eng.uc.pattern(z) for z in cc]);types,bp,L,R,lg,nl,nr,nbits=self.args
  if self.c.d==3:
   z=logsumexp(eng.mass(p,lab,eng.uc.tables[1:],eng.uc.st.args,eng.uc.st.last),axis=(0,1)) if glob else all_scores(pt,lab,self.o.bank[eng.prioridx[tuple(pi)]:eng.prioridx[tuple(pi)]+1],self.args)[0];return z,np.zeros((self.nb,7))
  bank,stat=self.get(glob,pi);z,g=derivative(pt,lab,bank,stat,bp,L,R,lg,nl,nr,nbits,types,self.full,self.statidx)
  return z,g

def unique(uc,cc):
 d={}
 for x in cc:d.setdefault(uc.key(x),x)
 return np.stack(list(d.values()))
class Runner:
 def __init__(self,a,d):
  self.eng=Engine(a,d);self.f=self.eng.f;self.c=self.f.c;self.d=d;ck=torch.load(a.point,map_location='cpu',weights_only=True);self.old=Model(ck['nin'],ck['width'],ck['kind']);self.old.load_state_dict(ck['state']);self.old.eval();self.sus=Susceptibility(self.eng) if d!=3 else None
 def score(self,cc,g,pi):
  e=self.eng;cc=unique(e.uc,cc);lab=self.c.logical_label(cc).astype(np.int64)
  if g:return logsumexp(e.mass(np.stack([e.uc.pattern(z) for z in cc]),lab,e.uc.tables[1:],e.uc.st.args,e.uc.st.last),axis=(0,1))
  pt=np.pad(cc,((0,0),(0,1)))[:,e.orb.indices]@e.orb.mask;idx=e.prioridx[tuple(pi)];return all_scores(pt,lab,e.orb.bank[idx:idx+1],e.orb.args)[0]
 def frame(self,s,seed):
  e=self.eng;_,raw=e.ir.decode(s,seed,True);old=np.concatenate([raw,np.stack([e.q.one(s,e.group[k],e.group,0) for k in range(4)])]);x,b,pa,post,pi,g,k=self.f.evidence(s)
  with torch.inference_mode():lp=self.old(torch.tensor(x),torch.tensor(b),torch.tensor(pa)).numpy().astype(float)
  h=e.fq.one(s,lp,e.group,0);cc=unique(e.uc,np.concatenate([old,h[None]]));z0=self.score(cc,g,pi);z,G=self.sus.grad(cc,g,pi) if self.d!=3 else (z0,np.zeros((len(x),7)));assert np.allclose(z-z.mean(),z0-z0.mean(),atol=1e-7),(self.d,g,z,z0);gap=z0[1]-z0[0];return old,cc,x,b,pa,pi,g,lp,gap,G

@njit(cache=True)
def fieldmass(pats,labels,prob,types,bp,L,R,lg,nl,nr,nbits,full,base,pi,hm,hi,hn,patmap):
 # prob: pure regime tables or one local mixture. base: modified pure block probabilities.
 out=np.full(2,-np.inf)
 for c in range(len(pats)):
  for kk in range(len(prob)):
   a=np.array([0.,-np.inf])
   for b in range(len(bp)-1):
    lo,high=bp[b],bp[b+1];tr=np.zeros((high-lo,4,4,4));mass=np.full(2,-np.inf)
    for t in range(lo,high):
     idx=full[t]
     if idx>=0:
      hmass=np.zeros((2,8,4))
      for h in range(2):
       for z in range(8):
        code=(pats[c,t]&(255<<(8*h)))^hm[t,h,z]
        for v in range(hn[t,h]):
         pat=patmap[code^hi[t,h,v]]
         for k in range(4):
          hmass[h,z,k]+=base[k,idx+2*h,pat[2*h]]*base[k,idx+2*h+1,pat[2*h+1]]
      for m in range(1<<nbits[b]):
       for i in range(nl[t]):
        for j in range(nr[t]):
         z0=(m&1)*4+(i&1)*2+(j&1);z1=((m>>1)&1)*4+((i>>1)&1)*2+((j>>1)&1)
         if len(prob)==4:tr[t-lo,m,i,j]=hmass[0,z0,kk]*hmass[1,z1,kk]
         else:
          for k in range(4):tr[t-lo,m,i,j]+=pi[k]*hmass[0,z0,k]*hmass[1,z1,k]
     else:
      for m in range(1<<nbits[b]):
       for i in range(nl[t]):
        for j in range(nr[t]):tr[t-lo,m,i,j]=prob[kk,types[t],pats[c,t]^lg[t,m]^L[t,i]^R[t,j]]
    for m in range(1<<nbits[b]):
     v=np.zeros(4);v[0]=1.;z=0.
     for t in range(lo,high):
      nxt=np.zeros(4)
      for i in range(nl[t]):
       for j in range(nr[t]):nxt[j]+=v[i]*tr[t-lo,m,i,j]
      scale=nxt.sum();z+=np.log(scale);v=nxt/scale
     k=(m&1)^((m>>1)&1);mass[k]=np.logaddexp(mass[k],z)
    a=xorstep(a,mass)
   for ell in range(2):out[ell]=np.logaddexp(out[ell],a[ell^labels[c]])
 return out

def setup_field(sus):
 types,bp,L,R,lg,nl,nr,nbits=sus.args;T=len(types);hm=np.zeros((T,2,8),np.int64);hi=np.zeros((T,2,16),np.int64);hn=np.ones((T,2),np.int64)
 for t in np.flatnonzero(sus.full>=0):
  ms=[0]
  for m in sus.lookup[int(types[t])]:ms+=[v^m for v in ms]
  for h in range(2):
   mask=255<<(8*h);v=sorted(set(q&mask for q in ms));hn[t,h]=len(v);hi[t,h,:len(v)]=v
   for z in range(8):hm[t,h,z]=(lg[t,((z>>2)&1)<<h]^L[t,((z>>1)&1)<<h]^R[t,(z&1)<<h])&mask
  assert hn[t,0]*hn[t,1]==len(ms)
  for m in range(4):
   for i in range(nl[t]):
    for j in range(nr[t]):assert (hm[t,0,(m&1)*4+(i&1)*2+(j&1)]^hm[t,1,((m>>1)&1)*4+((i>>1)&1)*2+((j>>1)&1)])==(lg[t,m]^L[t,i]^R[t,j])
 return hm,hi,hn

def fieldscore(r,cc,g,pi,pa,coef):
 if r.d==3:return r.score(cc,g,pi)
 su=r.sus;types,bp,L,R,lg,nl,nr,nbits=su.args;pt=np.pad(cc,((0,0),(0,1)))[:,su.o.indices]@su.o.mask;lab=r.c.logical_label(cc).astype(np.int64);bank=su.get(g,pi)[0];base=r.eng.group;v=base+coef@CH.T;mask=PAR[None,:]!=pa[:,None];a=logsumexp(np.where(mask[None],-np.inf,base),-1,keepdims=True);b=logsumexp(np.where(mask[None],-np.inf,v),-1,keepdims=True);lp=np.where(mask[None],base,v+a-b)
 if g:
  table=np.concatenate([lp,np.broadcast_to(r.eng.uc.st.lp[su.nb:],(4,*r.eng.uc.st.lp[su.nb:].shape))],axis=1);return logsumexp(r.eng.mass(np.stack([r.eng.uc.pattern(q) for q in cc]),lab,table,r.eng.uc.st.args,r.eng.uc.st.last),axis=(0,1))
 if not hasattr(su,'fieldargs'):su.fieldargs=setup_field(su)
 return fieldmass(pt,lab,bank,types,bp,L,R,lg,nl,nr,nbits,su.full,np.exp(lp),pi,*su.fieldargs,PAT)

class Net(nn.Module):
 def __init__(self,mode,width=32):
  super().__init__();self.mode=mode;self.net=nn.Sequential(nn.Linear(52,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,7));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias);self.register_buffer('ch',torch.tensor(CH,dtype=torch.float32));self.register_buffer('keep',torch.tensor([1,1,1,1,0,0,0] if mode in ('project_add','logical_add','fisher_add') else [1]*7,dtype=torch.float32))
 def forward(self,x,G,gap):
  # Orient susceptibility toward the incumbent class, invariant to relabeling logical classes.
  s=torch.where(gap>=0,1.,-1.);H=G*s[:,None,None];n=H.square().sum(-1).sqrt();d=H.shape[1];v=torch.cat([H.clamp(-2,2),torch.log1p(n)[...,None],(gap.abs()/np.sqrt(d)).clamp(0,10)[:,None,None].expand(-1,d,1)],-1)
  if self.mode in ('uniform','weighted','project_noinput','logical_noinput','fisher_noinput'):v=torch.zeros_like(v)
  return .6*torch.tanh(self.net(torch.cat([x,v],-1)))*self.keep

def sample_data(a):
 root=Path(a.out);root.mkdir(exist_ok=True);d=a.d;r=Runner(a,d);rows=[];start=time.monotonic()
 for seed,n in [(a.seed,a.n),(a.seed+1,a.val),(a.seed+2,a.cal)]:
  rng=np.random.default_rng(seed+d)
  for i in range(n):
   cond=['global','spatial','persistent'][i%3];pi=rng.dirichlet(np.ones(4)*[.35,1.,3.][(i//3)%3]);rt=a.r if i%2 else max(.001,a.r-rng.uniform(0,.025));e,s,_=r.f.sample(rng,pi,cond,rt,rho=rng.uniform(.3,.95));old,cc,x,b,pa,p,g,lp,gap,G=r.frame(s,seed*100000+i);tar=e[r.f.blocks]@(1<<np.arange(4));rows.append(dict(x=x,lp=lp.astype(np.float32),pa=pa,G=G.astype(np.float32),gap=gap,y=int(r.c.logical_label(e)),tar=tar,seed=seed,s=s,pi=p,glob=g,cc=cc))
  print('data',d,seed,n,round(time.monotonic()-start,1),flush=True)
 # save variable candidate support as padded arrays for exact source calibration
 N=max(len(v['cc']) for v in rows);cc=np.stack([np.pad(v['cc'],((0,N-len(v['cc'])),(0,0))) for v in rows]);np.savez_compressed(root/f'd{d}.npz',**{k:np.array([v[k] for v in rows]) for k in rows[0] if k!='cc'},cc=cc,nc=np.array([len(v['cc']) for v in rows]))

def pullback(lp,G,diag=False):
 # Frozen local proposal covariance on its observed parity slice.
 p=lp.softmax(-1);ch=torch.tensor(CH,dtype=lp.dtype);mu=p@ch
 C=torch.einsum('...a,ai,aj->...ij',p,ch,ch)-mu[...,None]*mu[...,None,:]
 if diag:C=torch.diag_embed(C.diagonal(dim1=-2,dim2=-1))
 h=torch.linalg.solve(C+.05*torch.eye(7,dtype=C.dtype),G[...,None]).squeeze(-1)
 return h/(h.norm(dim=-1,keepdim=True)+.05)

def train(a):
 out=Path(a.out);out.mkdir(exist_ok=True);ds=[];rows=[]
 for d in a.distances:
  v=np.load(Path(a.data)/f'd{d}.npz');vv={k:torch.tensor(v[k],dtype=torch.float32 if k in ('x','G','lp','gap') else None) for k in ('x','G','lp','gap','y','tar')};vv['pullback']=pullback(vv['lp'],vv['G']);vv['diag']=pullback(vv['lp'],vv['G'],True);ds.append((d,vv,v['seed']))
 for name in a.variants:
  torch.manual_seed(a.train_seed);net=Net(name);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);best=float('inf');state=None
  def calc(d,v,ix):
   x,G,lp,gap,y,tar=[v[k][ix] for k in ('x','G','lp','gap','y','tar')];coef=net(x,G,gap);pred=lp+coef@net.ch.T;ce=F.cross_entropy(pred.flatten(0,1),tar.flatten(),reduction='none').reshape_as(tar);norm=G.square().sum(-1).sqrt();weight=1+3*norm/(norm.mean(1,keepdim=True)+.05);weight=weight.clamp(max=8);weight=weight/weight.mean(1,keepdim=True);base=ce.mean();wce=(weight*ce).mean();h=v['diag' if name=='fisher_diag' else 'pullback'][ix] if name.startswith('fisher') else G/(norm[...,None]+.05);mom=pred.softmax(-1)@net.ch;truth=net.ch[tar];direction=((mom-truth)*h).sum(-1);projection=(weight*direction.square()).mean();margin=(2*y.float()-1)*(gap+(G*coef).sum((1,2)))/np.sqrt(d);logical=F.softplus(-margin).mean();reg=.02*coef.square().mean();
   if name=='uniform':loss=base
   elif name in ('weighted','sus_weighted'):loss=wce
   elif name.startswith('logical'):loss=base+.5*logical
   else:loss=wce+.25*projection
   return loss+reg,torch.stack([base,wce,projection,logical,(margin<0).float().mean()])
  for ep in range(a.epochs+1):
   if ep:
    net.train();jobs=[]
    for j,(d,v,seeds) in enumerate(ds):
     ix=torch.tensor(np.flatnonzero(seeds==a.seed));jobs.extend((j,q) for q in ix[torch.randperm(len(ix))].split(a.batch))
    for k in torch.randperm(len(jobs)):
     j,ix=jobs[k];d,v,_=ds[j];loss,_=calc(d,v,ix);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);opt.step()
   net.eval();rr=[]
   with torch.no_grad():
    for d,v,seeds in ds:
     ix=torch.tensor(np.flatnonzero(seeds==a.seed+1));
     for j in ix.split(a.batch):
      loss,metrics=calc(d,v,j);rr.append(np.r_[len(j),float(loss)*len(j),metrics.numpy()*len(j)])
   z=np.sum(rr,axis=0);z=z[1:]/z[0];rows.append(dict(model=name,epoch=ep,objective=z[0],ce=z[1],weighted_ce=z[2],projection=z[3],logical_nll=z[4],tangent_ler_pct=100*z[5]));print(name,ep,np.round(z,5),flush=True)
   if z[0]<best:best=z[0];state={k:v.detach().clone() for k,v in net.state_dict().items()}
  torch.save(dict(name=name,state=state),out/(name+'.pt'));writecsv(out/'training.csv',rows)

def models(folder):
 out={}
 for f in sorted(Path(folder).glob('*.pt')):
  z=torch.load(f,map_location='cpu',weights_only=True);n=Net(z['name']);n.load_state_dict(z['state']);n.eval();out[z['name']]=n
 return out

def coefs(nets,x,G,gap):
 with torch.inference_mode():return {k:net(torch.tensor(x[None]),torch.tensor(G[None],dtype=torch.float32),torch.tensor([gap],dtype=torch.float32))[0].numpy().astype(float) for k,net in nets.items()}

def candidate_score(r,s,old,pi,g,lp,coef,base_mass,oldkeys,cache):
 h=r.eng.fq.one(s,lp+coef@CH.T,r.eng.group,0)
 assert np.array_equal(r.c.syndrome(h),s)
 key=r.eng.uc.key(h)
 if key not in cache:
  z=base_mass if key in oldkeys else np.logaddexp(base_mass,r.score(h[None],g,pi));cache[key]=int(z[1]>z[0])
 label=cache[key];r.eng.recover(r.c,np.concatenate([old,h[None]]),label,s);return label

def original_test_draw(features,rng,group,pairs,rates):
 """Reproduce the original benchmark draw, including its RNG call order."""
 regime_rates=np.broadcast_to(rates[group],(len(features.tiles),rates.shape[1]))
 faults=(rng.random(regime_rates.shape)<regime_rates).astype(np.uint8)
 error=(rng.random(features.c.n)<features.p).astype(np.uint8)
 tile_errors=faults[:,:16].copy()
 for j,(u,v) in enumerate(pairs):
  tile_errors[:,u]^=faults[:,16+j]
  tile_errors[:,v]^=faults[:,16+j]
 error[features.tiles]=tile_errors[:,[0,1,4,5]] if features.d==3 else tile_errors
 return error,features.c.syndrome(error)

def evaluate(a):
 r=Runner(a,a.d);nets=models(a.fields);rng=np.random.default_rng(a.seed+(91287000 if a.original_sampling else 98765431));rows=[];start=time.monotonic();scales=json.loads((Path(a.fields)/'scales.json').read_text());G=4 if a.condition=='global' else 9
 if a.original_sampling:
  from noise import laws
  if a.condition!='global':raise ValueError('Original sampling requires global shifts.')
  pairs,rates,*_=laws(a.p,a.rt,'sparse')
 for j in range(G):
  for i in range(a.n):
   if a.original_sampling:e,s=original_test_draw(r.f,rng,j,pairs,rates)
   else:e,s,_=r.f.sample(rng,np.eye(4)[j] if a.condition=='global' else Q[j],a.condition,a.rt)
   y=int(r.c.logical_label(e));old,cc,x,b,pa,pi,g,lp,gap,grad=r.frame(s,a.seed*100000+j*a.n+i);base=int(gap>0);zz=r.score(old,True,pi);pred={'JSCC':int(zz[1]>zz[0]),'old hybrid':base};pred['BP+OSD0']=int(r.c.logical_label(r.eng.bp.decode(s)))
   if r.eng.mw is not None:pred['MWPM']=int(r.c.logical_label(r.eng.mw.decode(s)))
   base_mass=r.score(old,g,pi);oldkeys={r.eng.uc.key(h) for h in old};candidate_cache={}
   if a.d==3:
    for name in nets:
     for kind in ('proposal',):
      for suffix in ('',' raw'):pred[name+' '+kind+suffix]=base
   else:
    for name,coef in coefs(nets,x,grad,gap).items():
     for kind in ('proposal',):
      cache={0.:base}
      for suffix,scale in [('',scales[name][kind]),(' raw',1.)]:
       if scale not in cache:
        v=coef*scale
        if kind=='linear':label=int(gap+(grad*v).sum()>0)
        elif kind=='field':z=fieldscore(r,cc,g,pi,pa,v);label=int(z[1]>z[0])
        else:
         label=candidate_score(r,s,old,pi,g,lp,v,base_mass,oldkeys,candidate_cache)
        cache[scale]=label
       pred[name+' '+kind+suffix]=cache[scale]
   rows.append(dict(y=y,group=j,pred=pred))
  print(a.d,a.seed,a.condition,j,round(time.monotonic()-start,1),flush=True)
 Path(a.out).write_text(json.dumps(dict(d=a.d,seed=a.seed,n=a.n,condition=a.condition,rt=a.rt,rows=rows,backend=r.eng.backend,original_sampling=a.original_sampling)))

def calibrate(a):
 nets=models(a.fields);rows=[];scales=[0.,.5,1.];records=[]
 for d in a.distances:
  r=Runner(a,d);v=np.load(Path(a.data)/f'd{d}.npz');ix=np.flatnonzero(v['seed']==a.seed+2)
  for i in ix:
   s=v['s'][i];pi=v['pi'][i];g=bool(v['glob'][i]);cc=v['cc'][i,:v['nc'][i]];x=v['x'][i];pa=v['pa'][i];gap=v['gap'][i];grad=v['G'][i];y=int(v['y'][i]);lp=v['lp'][i];# regenerate exact old support using original RNG seed/index
   old,cc0,_,_,_,_,_,_,g0,_=r.frame(s,(a.seed+2)*100000+int(i-ix[0]));assert np.array_equal(cc,cc0) and np.isclose(gap,g0)
   base_mass=r.score(old,g,pi);oldkeys={r.eng.uc.key(h) for h in old};candidate_cache={}
   for name,coef in coefs(nets,x,grad,gap).items():
    for scale in scales:
     delta=scale*coef
     if scale:
      prop=candidate_score(r,s,old,pi,g,lp.astype(float),delta,base_mass,oldkeys,candidate_cache)
     else:prop=int(gap>0)
     for kind,pred in [('proposal',prop)]:records.append(dict(d=d,model=name,kind=kind,scale=scale,err=int(pred!=y)))
  print('calibration',d,len(ix),flush=True)
 sel={}
 for name in nets:
  sel[name]={}
  for kind in ('proposal',):
   rr=[]
   for scale in scales:
    v=[r for r in records if r['model']==name and r['kind']==kind and r['scale']==scale];ler=np.mean([np.mean([r['err'] for r in v if r['d']==d]) for d in a.distances]);rr.append((ler,scale));rows.append(dict(model=name,kind=kind,scale=scale,ler=100*ler,frames=len(v)))
   sel[name][kind]=min(rr)[1]
 writecsv(Path(a.fields)/'calibration.csv',rows);(Path(a.fields)/'scales.json').write_text(json.dumps(sel,indent=2));print(sel,flush=True)

def summary(folder):
 fs=[json.loads(p.read_text()) for p in Path(folder).glob('d*_s*.json')];rows=[];pairs=[];scens=[];rng=np.random.default_rng(71011)
 for d in sorted({f['d'] for f in fs}):
  ff=sorted([f for f in fs if f['d']==d],key=lambda f:f['seed']);W=Q if ff[0]['condition']=='global' else np.eye(9);S=len(ff);n=ff[0]['n'];G=W.shape[1];names=sorted(set.intersection(*(set(r['pred']) for f in ff for r in f['rows'])));A=np.array([[[[r['pred'][k]^r['y'] for k in names] for r in f['rows'] if r['group']==j] for j in range(G)] for f in ff]);R=100*W@A.mean((0,2));
  for k,m in enumerate(names):rows.append(dict(d=d,method=m,seeds=S,trials=S*G*n,avg_ler_pct=R[:,k].mean(),worst_ler_pct=R[:,k].max(),failures=int(A[:,:,:,k].sum())))
  for k,m in enumerate(names):
   for j in range(len(W)):scens.append(dict(d=d,method=m,shift=j,ler_pct=R[j,k]))
  for p in ('logical proposal raw','logical proposal','fisher proposal raw','fisher proposal','sus_weighted proposal raw','sus_weighted proposal'):
   for b in ('old hybrid','JSCC','uniform '+p.split(' ',1)[1],'weighted '+p.split(' ',1)[1],'sus_weighted '+p.split(' ',1)[1],'project_noinput '+p.split(' ',1)[1],'project_add '+p.split(' ',1)[1],'project '+p.split(' ',1)[1],'logical_noinput '+p.split(' ',1)[1],'logical_add '+p.split(' ',1)[1],'fisher_diag '+p.split(' ',1)[1],'fisher_noinput '+p.split(' ',1)[1],'fisher_add '+p.split(' ',1)[1]):
    if p==b or p not in names or b not in names:continue
    B=A[:,:,:,names.index(b)];P=A[:,:,:,names.index(p)];z=B-P;w=W.mean(0);ds=100*z.mean(2)@w;bs=[]
    for _ in range(8):
     ss=rng.integers(0,S,(250,S,1,1));ix=rng.integers(0,n,(250,S,G,n));a=z[ss,np.arange(G)[None,None,:,None],ix];bs.extend(100*(a.mean(3)@w).mean(1))
    lo,hi=np.quantile(bs,[.025,.975]);pairs.append(dict(d=d,baseline=b,proposed=p,delta_pp=ds.mean(),ci_low=lo,ci_high=hi,repairs=int(((B==1)&(P==0)).sum()),harms=int(((B==0)&(P==1)).sum()),seeds=S))
 for k,v in [('summary.csv',rows),('paired.csv',pairs),('scenarios.csv',scens)]:writecsv(Path(folder)/k,v)

def main():
 p=argparse.ArgumentParser();sp=p.add_subparsers(dest='cmd',required=True);a=sp.add_parser('data');b=sp.add_parser('train');c=sp.add_parser('calibrate');e=sp.add_parser('single');v=sp.add_parser('summarize');v.add_argument('folder')
 for t in (a,b,c,e):
  t.add_argument('--legacy',default='legacy');t.add_argument('--models',default='logical_models');t.add_argument('--point',default='complement_models/point.pt');t.add_argument('--p',type=float,default=.1);t.add_argument('--r',type=float,default=.095);t.add_argument('--mwpm',default='off');t.add_argument('--seed',type=int,default=71001)
 for t in (a,e):t.add_argument('--d',type=int,required=True);t.add_argument('--n',type=int,default=100);t.add_argument('--out',required=True)
 a.add_argument('--val',type=int,default=80);a.add_argument('--cal',type=int,default=80)
 for t in (b,c):t.add_argument('--data',default='sus_data');t.add_argument('--distances',nargs='+',type=int,default=[7,15,19,35]);
 b.add_argument('--out',default='sus_models');b.add_argument('--epochs',type=int,default=12);b.add_argument('--batch',type=int,default=16);b.add_argument('--train-seed',type=int,default=71901);b.add_argument('--variants',nargs='+',default=['fisher','fisher_diag','fisher_noinput','fisher_add'])
 for t in (c,e):t.add_argument('--fields',default='sus_models')
 e.add_argument('--original-sampling',action='store_true');e.add_argument('--condition',choices=['global','spatial'],default='global');e.add_argument('--rt',type=float,default=.099)
 a=p.parse_args();{'data':sample_data,'train':train,'calibrate':calibrate,'single':evaluate,'summarize':lambda a:summary(a.folder)}[a.cmd](a)
if __name__=='__main__':main()
