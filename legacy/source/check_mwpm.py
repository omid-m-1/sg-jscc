"""Preflight for real sparse-blossom MWPM, including the largest requested codes."""
import argparse,time
import numpy as np
from surface import SurfaceCode
from benchmark import SparseMWPM,label
from mwpm_control import MWPM

def main():
 p=argparse.ArgumentParser();p.add_argument('--distances',nargs='+',type=int,default=[3,7,15,19]);p.add_argument('--shots',type=int,default=3);p.add_argument('--p',type=float,default=.10);a=p.parse_args()
 import pymatching
 print('PyMatching version:',pymatching.__version__)
 rng=np.random.default_rng(7221)
 for d in a.distances:
  c=SurfaceCode(d);t=time.perf_counter();m=SparseMWPM(c,a.p);build=time.perf_counter()-t;ref=MWPM(c) if d<=19 else None;tt=[]
  for _ in range(a.shots):
   e=(rng.random(c.n)<a.p).astype(np.uint8);s=c.syndrome(e);t=time.perf_counter();z=m.decode(s);tt.append(time.perf_counter()-t);label(c,z,s)
   if ref is not None:assert z.sum()==ref.decode(s).sum(),'matching cost mismatch'
  print(f'd={d} qubits={c.n} setup_s={build:.4f} mean_decode_ms={1000*np.mean(tt):.4f} PASS',flush=True)
if __name__=='__main__':main()
