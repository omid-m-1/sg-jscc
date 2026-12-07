"""Verify local moment Jacobian and optimized candidate union scoring."""
from fisher_candidate import *
from types import SimpleNamespace

def main():
 from pathlib import Path
 import argparse
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--run-dir',type=Path,required=True)
 parser.add_argument('--p',type=float,default=.1)
 parser.add_argument('--r',type=float,default=.095)
 args=parser.parse_args()
 root=Path(__file__).resolve().parent.parent
 run=args.run_dir.resolve()
 rng=np.random.default_rng(7427);torch.manual_seed(7427);ch=torch.tensor(CH,dtype=torch.float64)
 for parity in (0,1):
  lp=torch.randn(8,16,dtype=torch.float64).masked_fill(torch.tensor(PAR)[None]!=parity,-1e8);G=torch.randn(8,7,dtype=torch.float64);u=torch.randn(8,7,dtype=torch.float64);p=lp.softmax(-1);mu=p@ch;C=torch.einsum('ba,ai,aj->bij',p,ch,ch)-mu[:,:,None]*mu[:,None,:];eps=1e-5;fd=((lp+eps*u@ch.T).softmax(-1)@ch-(lp-eps*u@ch.T).softmax(-1)@ch)/(2*eps);assert torch.allclose(fd,(C@u[...,None]).squeeze(-1),atol=1e-8);v=torch.linalg.solve(C+.05*torch.eye(7,dtype=C.dtype),G[...,None]).squeeze(-1);assert torch.allclose(pullback(lp,G),v/(v.norm(dim=-1,keepdim=True)+.05));print('Fisher moment Jacobian verified, parity',parity)
 a=SimpleNamespace(p=args.p,r=args.r,legacy=str(root/'legacy'),models=str(run/'logical_models'),point=str(run/'complement_models/point.pt'),mwpm='off')
 for d in (7,15,19):
  r=Runner(a,d)
  for mode in ('global','spatial'):
   e,s,_=r.f.sample(rng,np.ones(4)/4,mode,.081);old,cc,x,b,pa,pi,g,lp,gap,G=r.frame(s,741+d);u=rng.normal(size=G.shape)*.1;h=r.eng.fq.one(s,lp+u@CH.T,r.eng.group,0);pool=np.concatenate([old,h[None]]);z=r.score(pool,g,pi);z0=r.score(old,g,pi);label=candidate_score(r,s,old,pi,g,lp,u,z0,{r.eng.uc.key(t) for t in old},{});assert label==int(z[1]>z[0]);assert np.array_equal(r.c.syndrome(h),s);assert candidate_score(r,s,old,pi,g,lp,np.zeros_like(u),z0,{r.eng.uc.key(t) for t in old},{})==int(gap>0);print('candidate union verified',d,mode)
 print('PASS: 2 Fisher Jacobian checks, 6 candidate union and zero-field checks')
if __name__=='__main__':main()
