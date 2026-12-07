"""Physical-rate field learning with task-induced projection loss.
Original JSCC support and scope retained. Rate laws preserve each qubit marginal.
"""
from susceptibility import *
from coherence import PatchChain
from local_latent import physical_tile
from decoder import tables
from noise import banks_for
from scipy.special import softmax
GRID=np.array([.045,.060,.075,.085,.092,.096,.0985])
BITS4=((np.arange(16)[:,None]>>np.arange(4))&1)

def bank_at(p,rate,ty):
 # rate: one rate per block, orientation/activation as in the sparse source bank
 rate=np.asarray(rate);N=len(rate);out=np.ones((4,N,16));t=(p-rate)/(1-2*rate);P11=(1-rate)*t*t+rate*(1-t)**2;P01=t*(1-t);P00=1-2*p+P11
 for k,bank in enumerate(banks_for('sparse')):
  for b,block in enumerate(plaquettes):
   idx=np.flatnonzero(ty==b);mapping={q:i for i,q in enumerate(block)};pairs=[(mapping[u],mapping[v]) for u,v in bank if u in mapping and v in mapping];paired=set(sum(([u,v] for u,v in pairs),[]))
   for u,v in pairs:
    a=BITS4[:,u]+BITS4[:,v];out[k,idx]*=np.where(a[None]==0,P00[idx,None],np.where(a[None]==1,P01[idx,None],P11[idx,None]))
   for u in range(4):
    if u not in paired:out[k,idx]*=np.where(BITS4[None,:,u],p,1-p)
 return out

class RateStudy:
 def __init__(self,r):
  self.r=r;su=r.sus;self.grid=GRID*(r.f.p/.1);self.p=r.f.p;self.r0=r.f.r
  self.patches=[PatchChain(r.c,r.f.tiles,physical_tile(self.p,rr)) for rr in self.grid]
  if r.d==3:return
  eps=1e-5;dM=(tables(self.p,self.r0+eps)[0]-tables(self.p,self.r0-eps)[0])*self.p/(2*eps);M=su.M;su.dtab={};su.cache={}
  for typ,ms in su.lookup.items():
   D=np.zeros((4,65536,28),np.float64)
   for k in range(4):
    pp=np.stack([M[k,b,PAT[:,b]] for b in range(4)]);q=pp.prod(0)
    for b in range(4):D[k,:,7*b]=q*dM[k,b,PAT[:,b]]/np.maximum(pp[b],1e-300)
    for m in ms:D[k]+=D[k,IX^m]
   su.dtab[typ]=D
 def info(self,s,pi,g):
  f=self.r.f;L=max(1,len(f.tiles));ls=[]
  for patch in self.patches:
   ll,gl,_=patch.evaluate(s,pi[None],np.array([0.]));ls.append(logsumexp(gl)-np.log(4) if g else ll[0,0])
  ls=np.array(ls);mle=int(ls.argmax());feat=np.r_[np.clip((ls-ls.max())/L,-20,0),softmax(ls),self.grid[mle]/self.p,np.log1p(L)].astype(np.float32);return feat,float(self.grid[mle])
 def score(self,cc,g,pi,rate):
  r=self.r;su=r.sus
  if r.d==3:return r.score(cc,g,pi)
  types,bp,L,R,lg,nl,nr,nbits=su.args;pt=np.pad(cc,((0,0),(0,1)))[:,su.o.indices]@su.o.mask;lab=r.c.logical_label(cc).astype(np.int64);bank=su.get(g,pi)[0];probs=bank_at(self.p,rate,r.f.ty)
  if g:
   table=np.concatenate([np.log(np.maximum(probs,1e-300)),np.broadcast_to(r.eng.uc.st.lp[su.nb:],(4,*r.eng.uc.st.lp[su.nb:].shape))],axis=1);return logsumexp(r.eng.mass(np.stack([r.eng.uc.pattern(q) for q in cc]),lab,table,r.eng.uc.st.args,r.eng.uc.st.last),axis=(0,1))
  if not hasattr(su,'fieldargs'):su.fieldargs=setup_field(su)
  return fieldmass(pt,lab,bank,types,bp,L,R,lg,nl,nr,nbits,su.full,probs,pi,*su.fieldargs,PAT)

class RateNet(nn.Module):
 def __init__(self,name):
  super().__init__();self.name=name;self.net=nn.Sequential(nn.Linear(62,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1));nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
 def forward(self,x,G,gap,info):
  B,N,_=x.shape;s=torch.where(gap>=0,1.,-1.);g=G*s[:,None];gf=torch.stack([torch.asinh(g),torch.log1p(g.abs()),gap.abs().clamp(max=20)[:,None].expand(-1,N)/np.sqrt(N)],-1)
  if self.name in ('rate_uniform','rate_weighted','rate_project_noinput'):gf=torch.zeros_like(gf)
  feat=torch.cat([x,info[:,None].expand(-1,N,-1),gf],-1);v=.35*torch.tanh(self.net(feat).squeeze(-1));return (info[:,14,None]+v).clamp(.02,.995)

def generate(a):
 root=Path(a.out);root.mkdir(exist_ok=True);v=np.load(Path(a.data)/f'd{a.d}.npz');r=Runner(a,a.d);rr=RateStudy(r);G=[];infos=[];rates=[];truth=[];i0=0
 for seed in np.unique(v['seed']):
  rng=np.random.default_rng(seed+a.d);idx=np.flatnonzero(v['seed']==seed)
  for j,i in enumerate(idx):
   cond=['global','spatial','persistent'][j%3];p=rng.dirichlet(np.ones(4)*[.35,1.,3.][(j//3)%3]);rt=a.r if j%2 else max(.001,a.r-rng.uniform(0,.025));e,s,_=r.f.sample(rng,p,cond,rt,rho=rng.uniform(.3,.95));assert np.array_equal(s,v['s'][i]) and int(r.c.logical_label(e))==v['y'][i];pi=v['pi'][i];g=bool(v['glob'][i]);cc=v['cc'][i,:v['nc'][i]];z,grad=r.sus.grad(cc,g,pi);assert np.isclose(z[1]-z[0],v['gap'][i],atol=1e-6);info,mle=rr.info(s,pi,g);G.append(grad[:,0]);infos.append(info);rates.append(rt/a.p);truth.append(int(r.c.logical_label(e)))
  print('rate data',a.d,seed,len(idx),flush=True)
 np.savez_compressed(root/f'd{a.d}.npz',G=np.array(G,dtype=np.float32),info=np.array(infos),rate=np.array(rates,dtype=np.float32))

def fit(a):
 root=Path(a.out);root.mkdir(exist_ok=True);ds=[];rows=[]
 for d in a.distances:
  v=np.load(Path(a.data)/f'd{d}.npz');h=np.load(Path(a.rate_data)/f'd{d}.npz');ds.append((d,{k:torch.tensor(q,dtype=torch.float32) for k,q in {'x':v['x'],'gap':v['gap'],'G':h['G'],'info':h['info'],'rate':h['rate']}.items()},v['seed']))
 for name in ('rate_uniform','rate_weighted','rate_project_noinput','rate_project'):
  torch.manual_seed(73801);net=RateNet(name);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001);best=1e10;state=None
  def calc(v,ix):
   x,gap,G,info,t=[v[k][ix] for k in ('x','gap','G','info','rate')];pred=net(x,G,gap,info);e=pred-t[:,None];w=(1+3*G.abs()/(G.abs().mean(1,keepdim=True)+.1)).clamp(max=8);w=w/w.mean(1,keepdim=True);mse=e.square().mean();weighted=(w*e.square()).mean();proj=((G*e).sum(1)/(G.abs().sum(1)+.1)).square().mean();loss=mse if name=='rate_uniform' else (weighted if name=='rate_weighted' else weighted+proj);return loss,torch.stack([mse,weighted,proj])
  for ep in range(a.epochs+1):
   if ep:
    net.train();jobs=[]
    for j,(d,v,seeds) in enumerate(ds):
     ix=torch.tensor(np.flatnonzero(seeds==a.seed));jobs.extend((j,q) for q in ix[torch.randperm(len(ix))].split(16))
    for k in torch.randperm(len(jobs)):
     j,ix=jobs[k];loss,_=calc(ds[j][1],ix);opt.zero_grad();loss.backward();opt.step()
   net.eval();rr=[]
   with torch.no_grad():
    for d,v,seeds in ds:
     ids=torch.tensor(np.flatnonzero(seeds==a.seed+1));
     for ix in ids.split(16):loss,m=calc(v,ix);rr.append(np.r_[len(ix),float(loss)*len(ix),m.numpy()*len(ix)])
   z=np.sum(rr,axis=0);z=z[1:]/z[0];rows.append(dict(model=name,epoch=ep,loss=z[0],mse=z[1],weighted_mse=z[2],projected_error=z[3]));print(name,ep,z,flush=True)
   if z[0]<best:best=z[0];state={k:v.clone() for k,v in net.state_dict().items()}
  torch.save(dict(name=name,state=state),root/(name+'.pt'));writecsv(root/'training.csv',rows)

def loadrate(path):
 nets={}
 for p in sorted(Path(path).glob('*.pt')):
  z=torch.load(p,map_location='cpu',weights_only=True);n=RateNet(z['name']);n.load_state_dict(z['state']);n.eval();nets[z['name']]=n
 return nets

def estimates(rr,nets,x,G,gap,info,mle):
 out={'rate_MLE':np.full(len(x),mle)}
 with torch.inference_mode():
  for name,n in nets.items():out[name]=rr.p*n(torch.tensor(x[None]),torch.tensor(G[None],dtype=torch.float32),torch.tensor([gap],dtype=torch.float32),torch.tensor(info[None]))[0].numpy().astype(float)
 return out

def calibration(a):
 nets=loadrate(a.fields);rows=[]
 for d in a.distances:
  r=Runner(a,d);rr=RateStudy(r);v=np.load(Path(a.data)/f'd{d}.npz');h=np.load(Path(a.rate_data)/f'd{d}.npz');ids=np.flatnonzero(v['seed']==a.seed+2)
  for i in ids:
   cc=v['cc'][i,:v['nc'][i]];g=bool(v['glob'][i]);pi=v['pi'][i];info=h['info'][i];est=estimates(rr,nets,v['x'][i],h['G'][i],v['gap'][i],info,float(info[14]*a.p));y=v['y'][i]
   for name,rate in est.items():
    for w in (0.,.5,1.):
     z=rr.score(cc,g,pi,a.r+w*(rate-a.r)) if w else np.array([0.,v['gap'][i]]);rows.append(dict(d=d,method=name,scale=w,err=int((z[1]>z[0])!=y),glob=int(g)))
  print('rate calibration',d,len(ids),flush=True)
 sel={};summary=[]
 for name in sorted({z['method'] for z in rows}):
  sel[name]={}
  for scope in (0,1):
   cand=[]
   for w in (0.,.5,1.):
    v=[z for z in rows if z['method']==name and z['scale']==w and z['glob']==scope];ler=np.mean([np.mean([z['err'] for z in v if z['d']==d]) for d in a.distances if any(z['d']==d for z in v)]);cand.append((ler,w));summary.append(dict(method=name,scope=scope,scale=w,ler=100*ler,frames=len(v)))
   sel[name][str(scope)]=min(cand)[1]
 writecsv(Path(a.fields)/'calibration.csv',summary);(Path(a.fields)/'scales.json').write_text(json.dumps(sel,indent=2));print(sel,flush=True)

def replay(a):
 old=json.loads(Path(a.input).read_text());d=old['d'];r=Runner(a,d);rr=RateStudy(r);nets=loadrate(a.fields);sel=json.loads((Path(a.fields)/'scales.json').read_text());rng=np.random.default_rng(old['seed']+98765431);rows=[];t=time.monotonic();n=old['n'];cond=old['condition'];rt=old['rt']
 for j in range(4 if cond=='global' else 9):
  for i in range(n):
   ref=old['rows'][j*n+i];e,s,_=r.f.sample(rng,np.eye(4)[j] if cond=='global' else Q[j],cond,rt);y=int(r.c.logical_label(e));oldcc,cc,x,b,pa,pi,g,lp,gap,G=r.frame(s,old['seed']*100000+j*n+i);assert y==ref['y'] and int(gap>0)==ref['pred']['old hybrid'];pred=dict(ref['pred']);info,mle=rr.info(s,pi,g);est=estimates(rr,nets,x,G[:,0],gap,info,mle)
   for name,rate in est.items():
    for suffix,w in [(' raw',1.),('',sel[name][str(int(g))])]:
     z=rr.score(cc,g,pi,a.r+w*(rate-a.r)) if w else np.array([0.,gap]);pred[name+suffix]=int(z[1]>z[0])
   # Oracle uses true source/target simulator rate, not physical error or logical label.
   # Headroom only, not a deployable method.
   z=rr.score(cc,g,pi,np.full(len(x),rt));pred['rate oracle']=int(z[1]>z[0]);rows.append(dict(y=y,group=j,pred=pred))
  print('rate replay',d,old['seed'],j,round(time.monotonic()-t,1),flush=True)
 Path(a.out).write_text(json.dumps({**old,'rows':rows,'rate_replay':True}))

def main():
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);a=s.add_parser('data');b=s.add_parser('train');c=s.add_parser('calibrate');e=s.add_parser('replay');v=s.add_parser('summarize');v.add_argument('folder')
 for t in (a,b,c,e):
  t.add_argument('--legacy',default='legacy');t.add_argument('--models',default='logical_models');t.add_argument('--point',default='complement_models/point.pt');t.add_argument('--p',type=float,default=.1);t.add_argument('--r',type=float,default=.095);t.add_argument('--mwpm',default='off');t.add_argument('--seed',type=int,default=71001)
 for t in (a,b,c):t.add_argument('--data',default='sus_data')
 for t in (b,c):t.add_argument('--rate-data',default='rate_sus_data');t.add_argument('--distances',nargs='+',type=int,default=[7,15,19,35])
 a.add_argument('--d',required=True,type=int);a.add_argument('--out',default='rate_sus_data');b.add_argument('--out',default='rate_sus_models');b.add_argument('--epochs',type=int,default=15);c.add_argument('--fields',default='rate_sus_models');e.add_argument('--fields',default='rate_sus_models');e.add_argument('--input',required=True);e.add_argument('--out',required=True)
 a=p.parse_args();{'data':generate,'train':fit,'calibrate':calibration,'replay':replay,'summarize':lambda a:summary(a.folder)}[a.cmd](a)
if __name__=='__main__':main()
