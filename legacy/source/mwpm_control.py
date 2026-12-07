"""Exact uniform-weight matching using defect-pair savings vs independent boundary matches.
Replays physical trials in disagreement.run; verifies against recorded BP failures.
"""
import argparse,json
from pathlib import Path
import numpy as np
import networkx as nx
from surface import SurfaceCode
from local import W,checks,laws
from scalable import FastBP

class MWPM:
 def __init__(self,c):
  self.c=c; self.boundary=c.m; G=nx.Graph();G.add_nodes_from(range(c.m+1));self.edge={}
  for q,ck in enumerate(c.column_checks):
   a=int(ck[0]);b=int(ck[1]) if len(ck)==2 else c.m
   self.edge.setdefault(tuple(sorted((a,b))),q);G.add_edge(a,b)
  self.paths=dict(nx.all_pairs_shortest_path(G));self.dist=np.asarray([[len(self.paths[a][b])-1 for b in range(c.m+1)] for a in range(c.m+1)])
 def decode(self,s):
  z=np.flatnonzero(s); n=len(z);G=nx.Graph();G.add_nodes_from(range(n));bd=self.dist[z,self.boundary];D=self.dist[np.ix_(z,z)];ii,jj=np.where(np.triu(bd[:,None]+bd[None,:]-D,1)>0);G.add_weighted_edges_from((int(i),int(j),int(bd[i]+bd[j]-D[i,j])) for i,j in zip(ii,jj));pairs=nx.max_weight_matching(G,weight='weight');used={k for pair in pairs for k in pair};corr=np.zeros(self.c.n,np.uint8)
  for a,b in [(int(z[i]),int(z[j])) for i,j in pairs]+[(int(z[i]),self.boundary) for i in range(n) if i not in used]:
   path=self.paths[a][b]
   for u,v in zip(path[:-1],path[1:]):corr[self.edge[tuple(sorted((u,v)))]]^=1
  assert np.array_equal(self.c.syndrome(corr),s)
  return corr

def run(d,seed,n,p,r,rt,original):
 c=SurfaceCode(d);pairs,_,P,_,_=laws(p,r,'sparse');_,rates,_,_,_=laws(p,rt,'sparse');tiles=np.array([[(i+a)*d+j+b for a in range(W) for b in range(W)] for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)],int)
 rng=np.random.default_rng(seed);mwpm=MWPM(c);bp=FastBP(c,np.full(c.n,p),12);fail=[];prior=np.array([.45,.50,.03,.02])
 for i in range(n):
  g=rng.choice(4,len(tiles),p=prior);rr=rates[g]
  def draw():
   h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);loc=h[:,:16].copy()
   for j,(a,b) in enumerate(pairs):loc[:,a]^=h[:,16+j];loc[:,b]^=h[:,16+j]
   e[tiles]=loc;return e,c.syndrome(e)
  for _ in range(8):draw()
  e,s=draw();y=c.logical_label(e);assert int(c.logical_label(bp.decode(s))!=y)==original['failures']['BP+OSD0'][i]
  fail.append(int(c.logical_label(mwpm.decode(s))!=y))
 original['failures']['MWPM']=fail;original['ler']['MWPM']=float(np.mean(fail));return original
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('file',type=Path);a.add_argument('--high',action='store_true');z=a.parse_args();A=json.loads(z.file.read_text());p,r,rt=(.16,.15,.159) if z.high else (.08,.07,.079);A=run(A['d'],A['seed'],A['n'],p,r,rt,A);z.file.write_text(json.dumps(A));print(z.file,A['ler']['MWPM'],flush=True)
