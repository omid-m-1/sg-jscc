"""Neural augmentation of full JSCC; matched classical augmentation and signed evidence gate.
Source training and validation draws are independent of all test samples.
All scores concern the same syndrome-valid restricted orbit support.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
import argparse,sys,json,time,csv,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp,softmax
from neural_joint import Features,load_models,Model
from decoder import Q,PI
from noise import laws
from local_latent import TileOrbit,product_bank

torch.set_num_threads(1)

def writecsv(path,rows):
 if rows:
  with open(path,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

class Engine:
 def __init__(self,a,d):
  sys.path.insert(0,str(Path(a.legacy).resolve()/'source'))
  from fast_quotient import FastQuotient
  from quotient import Quotient
  from stripe_joint import Stripe
  from union_coset import UnionCoset,allmass,correction_for_label
  from benchmark import SparseMWPM
  from interaction_repair import InteractionRepair
  from scalable import FastBP
  self.f=Features(d,a.p,a.r);self.c=self.f.c;self.d=d;f=self.f;c=self.c
  self.group=np.log(np.maximum(f.M.astype(float)[:,f.ty],1e-15));tab=f.M.astype(float).mean(0)[f.ty]
  # Legacy tables are double precision. Use them for exact baseline reproduction.
  from decoder import tables
  M=tables(a.p,a.r)[0];self.group=np.log(np.maximum(M[:,f.ty],1e-15));tab=M.mean(0)[f.ty]
  self.q=Quotient(c,f.blocks,a.p,12);self.fq=FastQuotient(c,f.blocks,a.p,12);self.uc=UnionCoset(Stripe(c,f.blocks,a.p,tab),self.group);self.ir=InteractionRepair(self.q,tab,self.group);self.mass=allmass;self.recover=correction_for_label
  mix=f.priors@f.P;self.orb=TileOrbit(c,self.uc,a.p,mix,product_bank(M,f.priors));self.prioridx={tuple(p):i for i,p in enumerate(f.priors)};self.bp=FastBP(c,np.full(c.n,a.p),12)
  self.net=load_models(a.models)['unrolled_joint_bit'];self.mw=None;self.backend='off'
  if a.mwpm!='off':
   try:self.mw=SparseMWPM(c,a.p);self.backend='PyMatching'
   except ImportError:
    if a.mwpm=='required':raise
    if d<=19:
     from mwpm_control import MWPM
     self.mw=MWPM(c);self.backend='NetworkX uniform'
    else:self.backend='unavailable'
 def one(self,s,seed,truth):
  f=self.f;c=self.c;d=self.d;uc=self.uc
  times={};pred={}
  def tm(name,fn):
   t=time.process_time_ns();v=fn();times[name]=(time.process_time_ns()-t)/1e6;return v
  def label(x):
   assert np.array_equal(c.syndrome(x),s);return int(c.logical_label(x))
  def oldpool():
   _,raw=self.ir.decode(s,seed,True);return np.concatenate([raw,np.stack([self.q.one(s,self.group[k],self.group,0) for k in range(4)])])
  old=tm('legacy_pool',oldpool)
  x,base,pa,post,pi,glob,k=tm('evidence',lambda:f.evidence(s));loc=self.prioridx[tuple(pi)]
  def proposal(lp):return self.fq.one(s,lp,self.group,0)
  cp=tm('classical_proposal',lambda:proposal(np.log(np.maximum(base,1e-15)).astype(float)))
  def npred():
   with torch.inference_mode():lp=self.net(torch.from_numpy(x),torch.from_numpy(base),torch.from_numpy(pa)).numpy().astype(float)
   return proposal(lp)
  np_=tm('neural_proposal',npred)
  # Deduplicate all orbits once. Three pools each have the same original support;
  # two augmented pools add exactly one candidate, even if the orbit duplicates.
  uniq={};ids=[]
  for e in np.concatenate([old,cp[None],np_[None]]):
   key=uc.key(e)
   if key not in uniq:uniq[key]=len(uniq)
   ids.append(uniq[key])
  aidx=np.unique(ids[:-2]);cidx=np.unique(ids[:-1]);nidx=np.unique(ids[:-2]+[ids[-1]])
  # retrieve orbit representatives in first-occurrence order
  allx=np.concatenate([old,cp[None],np_[None]]);xx=allx[np.unique(ids,return_index=True)[1]]
  pats=np.stack([uc.pattern(z) for z in xx]);labels=np.array([label(z) for z in xx]);m=tm('global_mass',lambda:self.mass(pats,labels,uc.tables[1:],uc.st.args,uc.st.last))
  # Exact local tile scores on each restricted orbit. Per-orbit scores are summed
  # only within each candidate support. Reuse identical orbit geometry.
  from local_latent import all_scores,contract_one
  def localmass():
   pats=np.pad(xx,((0,0),(0,1)))[:,self.orb.indices]@self.orb.mask
   # all_scores separately for each orbit avoids duplicating expensive transfers
   return np.stack([all_scores(pats[i:i+1],labels[i:i+1],self.orb.bank[loc:loc+1],self.orb.args)[0] for i in range(len(xx))])
  lm=tm('local_mass',localmass)
  def sums(idx):
   z=logsumexp(m[idx],axis=0);g=logsumexp(z,axis=0);l=logsumexp(lm[idx],axis=0)
   return g,l,z
  go,lo,zo=sums(aidx);gc,lc,zc=sums(cidx);gn,ln,zn=sums(nidx)
  def lab(z):return int(z[1]>z[0])
  pred.update({'JSCC':lab(go),'JSCC local':lab(lo),'JSCC scope':lab(go if glob else lo),'JSCC + classical candidate':lab(gc),'JSCC + neural candidate':lab(gn),'Classical expanded scope':lab(gc if glob else lc),'Neural expanded scope':lab(gn if glob else ln),'Classical expanded local':lab(lc),'Neural expanded local':lab(ln),'Physics posterior BP':label(cp),'Neural BP':label(np_)})
  # Matched controls on augmented supports; each learned model sees 3 score experts:
  # coherent uniform regime, local tile, likelihood-selected pure regime.
  def feature(g,l,z,idx,extra):
   gaps=np.array([g[1]-g[0],l[1]-l[0],z[k,1]-z[k,0]],float)
   # bounded signed evidence, robust to extensive score scale across distances
   signed=np.tanh(gaps/4.)
   # Invariant features; no dependence on arbitrary choice of logical label.
   # Agreement and disagreement of expert scores are products of signed gaps.
   # normalized evidence difference distinguishes coherent vs local noise.
   # last input fields = global posterior (4), mixture (4), normalized gap, scope
   gp=x[0,-10:-6];gap=float(x[0,-2]);ctx=np.r_[abs(signed),np.log1p(np.minimum(abs(gaps),1e6))/10.,gp,pi,post.mean(0),np.log1p(len(idx))/3.,float(glob),np.tanh(gap),np.mean(s),np.log(d)/6.,float(extra)]
   return signed.tolist(),ctx.tolist()
  feats={name:feature(g,l,z,idx,len(idx)>len(aidx)) for name,g,l,z,idx in [('old',go,lo,zo,aidx),('classical',gc,lc,zc,cidx),('neural',gn,ln,zn,nidx)]}
  if self.mw is not None:pred['MWPM']=label(tm('mwpm',lambda:self.mw.decode(s)))
  pred['BP+OSD0']=label(tm('bp',lambda:self.bp.decode(s)))
  # Output logical labels can be recovered with the existing correction_for_label;
  # both labels have a syndrome-valid representative (logical Z toggle).
  for l in set(pred.values()):self.recover(c,old,l,s)
  return dict(y=int(truth),pred=pred,feat=feats,times=times,orbits=[len(aidx),len(cidx),len(nidx)],glob=int(glob))

class Gate(nn.Module):
 """Label-equivariant gated signed evidence. Nonnegative weights prevent
 overrides when all experts agree. Interaction variant sees pairwise agreement."""
 def __init__(self,nctx,kind='mlp',width=24):
  super().__init__();self.kind=kind;nin=nctx+(3 if kind=='interaction' else 0)
  self.head=nn.Linear(nin,3) if kind=='linear' else nn.Sequential(nn.Linear(nin,width),nn.SiLU(),nn.Linear(width,3))
  # neutral weights at initialization; optimize on source logical labels
  last=self.head if kind=='linear' else self.head[-1];nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
 def forward(self,g,x):
  if self.kind=='interaction':x=torch.cat([x,g[:,0:1]*g[:,1:2],g[:,0:1]*g[:,2:3],g[:,1:2]*g[:,2:3]],1)
  w=self.head(x).softmax(1);return 5*(w*g).sum(1)

def collect(a):
 eng=Engine(a,a.d);f=eng.f;d=a.d;rng=np.random.default_rng(a.seed+98765431);records=[];t=time.monotonic()
 e,s,_=f.sample(np.random.default_rng(a.seed+8851),np.ones(4)/4,'global',a.r);eng.one(s,a.seed,int(eng.c.logical_label(e)))
 # Independent source distribution draws; test weights not exposed to the gate.
 if a.condition=='train':
  groups=9
  for j in range(groups):
   cond=['global','spatial','persistent'][j//3]
   for i in range(a.n):
    pi=rng.dirichlet(np.ones(4)*[.35,1.,3.][j%3]);rate=a.r if i%2 else max(.001,a.r-rng.uniform(0,.025));e,s,g=f.sample(rng,pi,cond,rate,rho=rng.uniform(.3,.95));row=eng.one(s,a.seed*100000+j*a.n+i,int(eng.c.logical_label(e)));row.update(group=j,domain=j//3,condition=cond);records.append(row)
   print(d,a.seed,j,round(time.monotonic()-t,1),flush=True)
 else:
  groups=4 if a.condition=='global' else 9
  # global fixed regime samples, exactly one group per physical regime
  for j in range(groups):
   for i in range(a.n):
    pi=np.eye(4)[j] if a.condition=='global' else Q[j];e,s,g=f.sample(rng,pi,a.condition,a.rt,a.target_family,a.rho);row=eng.one(s,a.seed*100000+j*a.n+i,int(eng.c.logical_label(e)));row.update(group=j,domain={'global':0,'spatial':1,'persistent':2}[a.condition],condition=a.condition);records.append(row)
   print(d,a.seed,j,round(time.monotonic()-t,1),flush=True)
 out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(dict(d=d,seed=a.seed,n=a.n,p=a.p,r=a.r,rt=a.rt,condition=a.condition,target_family=a.target_family,rho=a.rho,backend=eng.backend,rows=records,seconds=time.monotonic()-t)))

def dataset(fs,support):
 rows=[r for f in fs for r in f['rows']];g=torch.tensor([r['feat'][support][0] for r in rows],dtype=torch.float32);x=torch.tensor([r['feat'][support][1] for r in rows],dtype=torch.float32);y=torch.tensor([r['y'] for r in rows],dtype=torch.float32);dom=torch.tensor([r['group'] for r in rows]);return g,x,y,dom

def train(a):
 fs=[json.loads(p.read_text()) for p in Path(a.input).glob('*.json')];assert fs and all(f['condition']=='train' for f in fs);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 # hold out whole source seeds; no test tuning
 seeds=sorted(set(f['seed'] for f in fs));assert len(seeds)>=2;tr=[f for f in fs if f['seed']!=seeds[-1]];va=[f for f in fs if f['seed']==seeds[-1]];logs=[]
 for support in ('old','classical','neural'):
  G,X,Y,D=dataset(tr,support);V,U,T,E=dataset(va,support)
  for kind,objective in [('linear','erm'),('mlp','erm'),('interaction','erm'),('interaction','robust')]:
   for seed in a.train_seeds:
    torch.manual_seed(seed);net=Gate(X.shape[1],kind);opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.005);best=1e9;state=None
    for ep in range(a.epochs):
     pred=net(G,X);ce=F.binary_cross_entropy_with_logits(pred,Y,reduction='none');
     if objective=='robust':
      # group regret above the best fixed score expert on that source group.
      # This baseline is a constant during optimization, not test oracle.
      fixed=F.binary_cross_entropy_with_logits(5*G,Y[:,None].expand_as(G),reduction='none');losses=[]
      for j in torch.unique(D):
       m=D==j;losses.append(ce[m].mean()-fixed[m].mean(0).min())
      r=torch.stack(losses);loss=.5*ce.mean()+.5*torch.logsumexp(8*r,0)/8
     else:loss=ce.mean()
     opt.zero_grad();loss.backward();opt.step()
     with torch.no_grad():
      v=net(V,U);val=F.binary_cross_entropy_with_logits(v,T,reduction='none');metric=float(val.mean());worst=max(float(val[E==j].mean()) for j in torch.unique(E));criterion=metric if objective=='erm' else .5*(metric+worst)
      if criterion<best:best=criterion;state={k:v.detach().clone() for k,v in net.state_dict().items()}
     if ep in (0,a.epochs-1):logs.append(dict(support=support,kind=kind,objective=objective,seed=seed,epoch=ep,train=float(loss.detach()),val_nll=metric,val_worst_nll=worst,val_ler=float(((v>0)!=T.bool()).float().mean())))
    torch.save(dict(kind=kind,nctx=X.shape[1],state=state,seed=seed,support=support,objective=objective),out/f'{support}_{kind}_{objective}_{seed}.pt')
 writecsv(out/'training.csv',logs)

def summarize(a):
 fs=[json.loads(p.read_text()) for p in Path(a.input).glob('*.json')];nets={}
 for p in Path(a.gates).glob('*.pt'):
  z=torch.load(p,weights_only=True,map_location='cpu');net=Gate(z['nctx'],z['kind']);net.load_state_dict(z['state']);net.eval();nets.setdefault((z['support'],z['kind'],z['objective']),[]).append(net)
 assert fs and nets;out=Path(a.out);out.mkdir(parents=True,exist_ok=True);results=[];scenarios=[];pairs=[];rng=np.random.default_rng(13001)
 for f in fs:
  for support in ('old','classical','neural'):
   g,x,y,_=dataset([f],support)
   for r,v in zip(f['rows'],g):r['pred'][support+' equal evidence']=int(v.sum()>0)
   for (ss,k,o),models in nets.items():
    if ss!=support:continue
    with torch.no_grad():v=torch.stack([m(g,x) for m in models]).mean(0)
    for r,lab in zip(f['rows'],(v>0).int().tolist()):r['pred'][support+' '+k+' '+o]=lab
  # retain actual predictions and labels, not just aggregate table
  (out/f"d{f['d']}_s{f['seed']}.json").write_text(json.dumps(f))
 for d in sorted(set(f['d'] for f in fs)):
  ff=sorted([f for f in fs if f['d']==d],key=lambda f:f['seed']);n=ff[0]['n'];W=Q if ff[0]['condition']=='global' else np.eye(9);S=len(ff);G=W.shape[1];names=sorted(set.intersection(*(set(r['pred']) for f in ff for r in f['rows'])));F0=np.array([[[[r['pred'][m]^r['y'] for m in names] for r in f['rows'] if r['group']==j] for j in range(G)] for f in ff]);R=100*W@F0.mean((0,2));bar=W.mean(0);allrows=[r for f in ff for r in f['rows']]
  for i,m in enumerate(names):
   results.append(dict(d=d,method=m,seeds=S,trials=len(allrows),avg_ler_pct=R[:,i].mean(),worst_ler_pct=R[:,i].max(),failures=int(F0[:,:,:,i].sum()),backend=ff[0]['backend']))
   for j in range(len(W)):scenarios.append(dict(d=d,method=m,shift=j,ler_pct=R[j,i]))
  for b,p in [('JSCC','JSCC + neural candidate'),('JSCC + classical candidate','JSCC + neural candidate'),('Classical expanded scope','Neural expanded scope'),('Neural expanded scope','neural interaction robust'),('neural mlp erm','neural interaction robust'),('neural interaction erm','neural interaction robust'),('classical interaction robust','neural interaction robust'),('JSCC','neural interaction robust')]:
   z=F0[:,:,:,names.index(b)]-F0[:,:,:,names.index(p)];D=100*z.mean(2)@bar;bs=[]
   for _ in range(8):
    ss=rng.integers(0,S,(250,S,1,1));ix=rng.integers(0,n,(250,S,G,n));v=z[ss,np.arange(G)[None,None,:,None],ix];bs.extend(100*(v.mean(3)@bar).mean(1))
   lo,hi=np.quantile(bs,[.025,.975]);pairs.append(dict(d=d,baseline=b,proposed=p,delta_pp=D.mean(),ci_low=lo,ci_high=hi,seed_wins=int((D>1e-10).sum()),disagreements=int(np.count_nonzero(z))))
 writecsv(out/'summary.csv',results);writecsv(out/'scenarios.csv',scenarios);writecsv(out/'paired.csv',pairs)

if __name__=='__main__':
 p=argparse.ArgumentParser();sp=p.add_subparsers(dest='cmd',required=True);s=sp.add_parser('single');b=sp.add_parser('run');t=sp.add_parser('train');v=sp.add_parser('summarize')
 for a in (s,b):
  a.add_argument('--legacy',default='legacy');a.add_argument('--models',default='logical_models');a.add_argument('--out',required=True);a.add_argument('--p',type=float,default=.10);a.add_argument('--r',type=float,default=.095);a.add_argument('--rt',type=float,default=.099);a.add_argument('--rho',type=float,default=.8);a.add_argument('--condition',choices=['train','global','spatial','persistent'],default='global');a.add_argument('--target-family',choices=['sparse','full','mixed'],default='sparse');a.add_argument('--mwpm',choices=['required','auto','off'],default='required');a.add_argument('--n',type=int,default=10)
 s.add_argument('--d',type=int,required=True);s.add_argument('--seed',type=int,required=True);b.add_argument('--distances',nargs='+',type=int,default=[3,7,15,19,101,201,301]);b.add_argument('--seeds',nargs='+',type=int,default=[28101,28107,28111,28119,28123]);b.add_argument('--workers',type=int,default=1)
 t.add_argument('--input',required=True);t.add_argument('--out',required=True);t.add_argument('--epochs',type=int,default=150);t.add_argument('--train-seeds',nargs='+',type=int,default=[101,103,107]);v.add_argument('--input',required=True);v.add_argument('--gates',required=True);v.add_argument('--out',required=True);a=p.parse_args()
 if a.cmd=='single':collect(a)
 elif a.cmd=='train':train(a)
 elif a.cmd=='summarize':summarize(a)
 else:
  if a.mwpm=='required':import pymatching
  root=Path(a.out);root.mkdir(parents=True,exist_ok=True);jobs=[]
  for d in a.distances:
   for seed in a.seeds:
    dst=root/f'd{d}_s{seed}.json';cmd=[sys.executable,__file__,'single','--d',str(d),'--seed',str(seed),'--out',str(dst)]
    for k in ('legacy','models','p','r','rt','rho','condition','target_family','mwpm','n'):cmd+=['--'+k.replace('_','-'),str(getattr(a,k))]
    jobs.append((dst,cmd))
  def go(z):
   dst,cmd=z
   if dst.exists():raise FileExistsError(dst)
   with open(dst.with_suffix('.log'),'w') as f:rc=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT).returncode
   print(dst.stem,rc,flush=True);return rc
  with ThreadPoolExecutor(a.workers) as ex:rc=list(ex.map(go,jobs))
  if any(rc):raise SystemExit('Failed jobs')
