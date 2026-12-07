"""Verify actual native matching and physical correction validity at all sizes."""
import argparse,numpy as np,time
from decoder import SurfaceCode,NativeMWPM,geometry,tables,physical_events

def main():
 p=argparse.ArgumentParser();p.add_argument('--distances',nargs='+',type=int,default=[3,7,15,19]);p.add_argument('--shots',type=int,default=3);p.add_argument('--fault-mwpm',action='store_true');a=p.parse_args();import pymatching;print('PyMatching',pymatching.__version__);rng=np.random.default_rng(8901)
 for d in a.distances:
  c=SurfaceCode(d);m=NativeMWPM(c,.1);models=[m]
  if a.fault_mwpm:
   tiles,_,_=geometry(c);_,_,pairs,rates=tables(.1,.095);models.extend(NativeMWPM(c,.1,physical_events(c,tiles,.1,pairs,rates,k)) for k in range(4))
  for model in models:
   for _ in range(a.shots):
    s=c.syndrome((rng.random(c.n)<.1).astype(np.uint8));x=model.decode(s);assert np.array_equal(c.syndrome(x),s)
  print(d,'PASS',len(models),'matching graphs',flush=True)
if __name__=='__main__':main()
