"""Deterministic finite-difference tests for exact restricted-orbit sensitivity."""
from rate_susceptibility import *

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
 a=argparse.Namespace(p=args.p,r=args.r,legacy=str(root/'legacy'),models=str(run/'logical_models'),point=str(run/'complement_models/point.pt'),mwpm='off');rng=np.random.default_rng(703)
 for rt in [.045,.076,.095,.099]:
  assert np.allclose(bank_at(args.p,np.full(4,rt),np.arange(4)),tables(args.p,rt)[0],atol=1e-12)
 for d in (7,15,19):
  r=Runner(a,d)
  for mode in ('global','spatial'):
   e,s,_=r.f.sample(rng,np.ones(4)/4,mode,.081);old,cc,x,b,pa,pi,_,lp,_,_=r.frame(s,10)
   for g in (True,False):
    z,G=r.sus.grad(cc,g,pi);ref=r.score(cc,g,pi);zz=fieldscore(r,cc,g,pi,pa,np.zeros_like(G));assert np.allclose(z,ref,atol=1e-7) and np.allclose(z,zz,atol=1e-7);u=rng.normal(size=G.shape);u/=np.linalg.norm(u);eps=1e-4;up=fieldscore(r,cc,g,pi,pa,eps*u);dn=fieldscore(r,cc,g,pi,pa,-eps*u);fd=((up[1]-up[0])-(dn[1]-dn[0]))/(2*eps);ad=(G*u).sum();assert np.isclose(fd,ad,atol=1e-5);print('Walsh',d,mode,g,fd,ad,flush=True)
  rr=RateStudy(r)
  for g in (True,False):
   z,G=r.sus.grad(cc,g,pi);z0=rr.score(cc,g,pi,np.full(len(x),a.r));assert np.allclose(z,z0,atol=1e-7);u=rng.normal(size=len(x));u/=np.linalg.norm(u);eps=1e-5;up=rr.score(cc,g,pi,a.r+.1*eps*u);dn=rr.score(cc,g,pi,a.r-.1*eps*u);fd=((up[1]-up[0])-(dn[1]-dn[0]))/(2*eps);ad=(G[:,0]*u).sum();assert np.isclose(fd,ad,atol=1e-4);print('rate',d,g,fd,ad,flush=True)
 print('PASS: 18 derivative checks and baseline equivalence, physical-law normalization')
if __name__=='__main__':main()
