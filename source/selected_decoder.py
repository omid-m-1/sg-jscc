"""Research API for the selected susceptibility-guided logical JSCC proposal.
Use strength=1 for the experimental candidate; strength=0 is the source-calibrated fallback.
"""
from fisher_candidate import Runner,Net,CH,coefs
from types import SimpleNamespace
from pathlib import Path
import numpy as np,torch,argparse

class Decoder:
 def __init__(self,d,p=.10,r=.095,strength=1.,root=None,run_dir=None):
  root=Path(root) if root else Path(__file__).resolve().parent.parent
  run=Path(run_dir).resolve() if run_dir is not None else root
  if not 0<=strength<=1:raise ValueError('strength must be between zero and one')
  a=SimpleNamespace(p=p,r=r,legacy=str(root/'legacy'),models=str(run/'logical_models'),point=str(run/'complement_models/point.pt'),mwpm='off')
  self.r=Runner(a,d);self.strength=strength;self.net=Net('logical');self.net.load_state_dict(torch.load(run/'fisher_compare/logical.pt',map_location='cpu',weights_only=True)['state']);self.net.eval()
 def decode(self,s,seed=1):
  r=self.r;s=np.asarray(s,dtype=np.uint8);assert s.shape==(r.c.m,)
  old,cc,x,b,pa,pi,g,lp,gap,G=r.frame(s,seed)
  if self.strength==0 or r.d==3:return r.eng.recover(r.c,cc,int(gap>0),s)
  delta=coefs({'selected':self.net},x,G,gap)['selected']*self.strength;h=r.eng.fq.one(s,lp+delta@CH.T,r.eng.group,0);pool=np.concatenate([old,h[None]]);z=r.score(pool,g,pi);return r.eng.recover(r.c,pool,int(z[1]>z[0]),s)

def main():
 p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--p',type=float,default=.10);p.add_argument('--r',type=float,default=.095);p.add_argument('--d',type=int,default=7);p.add_argument('--n',type=int,default=10);p.add_argument('--strength',type=float,default=1.);a=p.parse_args();dec=Decoder(a.d,p=a.p,r=a.r,strength=a.strength,run_dir=a.run_dir);rng=np.random.default_rng(83201);fail=0
 for i in range(a.n):
  e,s,_=dec.r.f.sample(rng,np.ones(4)/4,'spatial',.076);h=dec.decode(s,seed=83201+i);assert np.array_equal(dec.r.c.syndrome(h),s);fail+=int(dec.r.c.logical_label(e)!=dec.r.c.logical_label(h))
 print(f'{a.n} valid corrections; logical failures {fail}/{a.n}. Smoke test only.')
if __name__=='__main__':main()
