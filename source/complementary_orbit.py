"""Train a complementary neural proposal against the existing JSCC orbit pool.
Matched same-init ordinary orbit loss vs missing-orbit contrastive training.
Source only. Teacher true-error orbit never used in deployment candidate pool.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,sys,csv,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from neural_joint import Model
from neural_orbit import OrbitData
from neural_completion import writecsv

def build(a,fs):
 out=[]
 for d in sorted(set(f['d'] for f in fs)):
  o=OrbitData(d,a.p,a.r,a.legacy);feat=o.feat;c=o.c;uc=o.uc
  sys.path.insert(0,str(Path(a.legacy).resolve()/'source'))
  from quotient import Quotient
  from interaction_repair import InteractionRepair
  from decoder import tables
  M=tables(a.p,a.r)[0];group=np.log(np.maximum(M[:,feat.ty],1e-15));q=Quotient(c,feat.blocks,a.p,12);ir=InteractionRepair(q,M.mean(0)[feat.ty],group)
  vv=[]
  for file in [f for f in fs if f['d']==d]:
   rng=np.random.default_rng(file['seed']+98765431);n=file['n'];jdx=0
   for j in range(9):
    cond=['global','spatial','persistent'][j//3]
    for i in range(n):
     pi=rng.dirichlet(np.ones(4)*[.35,1.,3.][j%3]);rate=a.r if i%2 else max(.001,a.r-rng.uniform(0,.025));e,s,_=feat.sample(rng,pi,cond,rate,rho=rng.uniform(.3,.95));rec=file['rows'][jdx];jdx+=1;y=int(c.logical_label(e));assert y==rec['y'];x,b,pa,*_=feat.evidence(s)
     # Full original candidate pool, same random perturbation seed.
     _,raw=ir.decode(s,file['seed']*100000+j*n+i,True);cc=np.concatenate([raw,np.stack([q.one(s,group[k],group,0) for k in range(4)])]);uniq={}
     for z in cc:uniq.setdefault(uc.key(z),z)
     missing=uc.key(e) not in uniq;pts=list(uniq.values());oldpat=np.stack([uc.pattern(z) for z in pts]);ls=c.logical_label(np.stack(pts)).astype(int)
     # Check legacy score against source record; confirms exact replay.
     from benchmark import jscc
     assert int(jscc(uc,cc)[0])==rec['pred']['JSCC'],(d,file['seed'],j,i)
     n0=len(pts);pat=np.pad(oldpat,((0,13-n0),(0,0)));lab=np.pad(ls,(0,13-n0));valid=np.arange(13)<n0;bad=rec['pred']['JSCC']!=y
     vv.append((x,b,pa,uc.pattern(e),pat,lab,valid,y,float(missing),float(bad)))
  arr=tuple(torch.from_numpy(np.asarray([v[j] for v in vv])) for j in range(10));out.append((o,arr));print('data',d,len(vv),'missing',float(arr[-2].mean()),'JSCC failure',float(arr[-1].mean()),flush=True)
 return out

def train(a):
 fs=[json.loads(p.read_text()) for p in sorted(Path(a.input).glob('d*_s*.json'))];fs=[f for f in fs if f['d'] in a.distances];seeds=sorted(set(f['seed'] for f in fs));assert len(seeds)>=2 and all(f['condition']=='train' for f in fs);tr=build(a,[f for f in fs if f['seed']!=seeds[-1]]);va=build(a,[f for f in fs if f['seed']==seeds[-1]]);out=Path(a.out);out.mkdir(exist_ok=True);rows=[]
 ck=torch.load(a.init,weights_only=True,map_location='cpu')
 for mode in a.only:
  torch.manual_seed(a.seed);net=Model(ck['nin'],ck['width'],ck['kind']);net.load_state_dict(ck['state']);opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.0005);best=1e10;state=None
  def calc(o,arr,ix):
   x,b,pa,teacher,pat,lab,valid,y,missing,bad=[t[ix] for t in arr];B,N,_=x.shape;lp=net(x.reshape(-1,x.shape[-1]),b.reshape(-1,16),pa.reshape(-1)).log_softmax(-1).reshape(B,1,N,16);tar=teacher[:,:N];point=-lp[:,0].gather(-1,tar[:,:,None]).squeeze(-1).mean(1)
   mass=o.mass_torch(lp,teacher[:,None],y[:,None],torch.ones(B,1,dtype=torch.bool),'sum');true=mass.gather(1,y[:,None]).squeeze(1);orb=-true/N
   wrong=o.mass_torch(lp,pat,lab,valid,'sum').gather(1,(1-y)[:,None]).squeeze(1)
   # Correct orbit versus incumbent wrong logical mass. Only missing teacher
   # orbits get the contrastive term; weight source errors of the incumbent.
   delta=(wrong-true)/np.sqrt(N);con=F.softplus(delta)*missing*(1+3*bad)
   if mode=='point':loss=point.mean()
   elif mode=='orbit':loss=(orb+.1*point).mean()
   else:loss=(orb+.1*point).mean()+a.weight*con.mean()
   return loss,torch.stack([point.mean(),orb.mean(),con.mean()])
  for ep in range(a.epochs):
   net.train();ll=[];jobs=[(j,ix) for j,(o,v) in enumerate(tr) for ix in torch.randperm(len(v[0])).split(a.batch)]
   for k in torch.randperm(len(jobs)):
    j,ix=jobs[k];v,_=calc(*tr[j],ix);opt.zero_grad();v.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();ll.append(float(v.detach()))
   net.eval();rr=[];n=0;val=0.
   with torch.no_grad():
    for o,v in va:
     for ix in torch.arange(len(v[0])).split(a.batch):z,m=calc(o,v,ix);rr.append(m.numpy());val+=float(z)*len(ix);n+=len(ix)
   val/=n;stats=np.mean(rr,axis=0);rows.append(dict(mode=mode,epoch=ep,train_loss=np.mean(ll),val_loss=val,point_nll=stats[0],orbit_nll=stats[1],complement_loss=stats[2]));print(mode,ep,val,stats,flush=True)
   if val<best:best=val;state={k:v.detach().clone() for k,v in net.state_dict().items()}
  torch.save(dict(kind=ck['kind'],nin=ck['nin'],width=ck['width'],state=state,mode=mode,seed=a.seed,train_seeds=seeds[:-1],val_seed=seeds[-1]),out/f'{mode}.pt')
 writecsv(out/'training.csv',rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--input',default='completion_train');p.add_argument('--legacy',default='legacy');p.add_argument('--init',default='logical_models/unrolled_joint_bit.pt');p.add_argument('--out',required=True);p.add_argument('--only',nargs='+',choices=['point','orbit','complement'],default=['point','orbit','complement']);p.add_argument('--distances',nargs='+',type=int,default=[7,15,19]);p.add_argument('--p',type=float,default=.10);p.add_argument('--r',type=float,default=.095);p.add_argument('--seed',type=int,default=36001);p.add_argument('--epochs',type=int,default=4);p.add_argument('--lr',type=float,default=.0005);p.add_argument('--batch',type=int,default=16);p.add_argument('--weight',type=float,default=.5);train(p.parse_args())
