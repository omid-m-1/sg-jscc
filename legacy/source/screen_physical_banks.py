"""Development-only physical-channel search without any learned-test LER queries.

Find *matched-count, disjoint, local correlated-pair* banks whose rare and
common fault models have equal individual check marginal U, but produce
different optimal logical decisions at the fixed declared deployment prior.
Uses exact independent fault-mechanism convolution at d3/d5; no model training,
checkpoint selection, held-out deployment samples or hardcoded target labels.
The selection uses a target-shift hypothesis by design: NOT blind topology test.
"""
import argparse,itertools,json,hashlib,random,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from surface import SurfaceCode
from surface_run import PI0,TEST
from exact_physics import exact_joint

class SpecChannel:
 def __init__(self,code,banks,p,r,name='explicit_physically_screened_bank'):
  self.code=code;self.p=p;self.r=r;self.banks=[tuple(tuple(int(v) for v in e) for e in bank) for bank in banks]
  assert len(self.banks)==4
  assert len(set(map(len,self.banks)))==1
  self.singles=[];self.partner=[];self.U=np.empty((code.m,4))
  for k,bank in enumerate(self.banks):
   flat=[v for e in bank for v in e]
   assert len(flat)==len(set(flat))
   t=np.full(code.n,p)
   for u,v in bank:t[u]=t[v]=(p-r)/(1-2*r)
   self.singles.append(t)
   partner=np.full(code.n,-1,int)
   char=np.array([np.prod(1-2*t[qu]) for qu in code.check_vars],float)
   for u,v in bank:
    partner[u]=v;partner[v]=u
    for a in set(map(int,code.column_checks[u]))^set(map(int,code.column_checks[v])):char[a]*=1-2*r
   self.partner.append(partner)
   self.U[:,k]=(1-char)*.5
  self.digest=hashlib.sha256(json.dumps(dict(d=code.d,p=p,r=r,banks=self.banks),sort_keys=True).encode()).hexdigest()
 def sample(self,groups,rng):
  groups=np.asarray(groups,dtype=int)
  out=np.zeros((len(groups),self.code.n),dtype=np.uint8)
  for k,bank in enumerate(self.banks):
   ix=np.flatnonzero(groups==k)
   if not len(ix):continue
   e=(rng.random((len(ix),self.code.n))<self.singles[k]).astype(np.uint8)
   for u,v in bank:
    b=(rng.random(len(ix))<self.r).astype(np.uint8)
    e[:,u]^=b;e[:,v]^=b
   out[ix]=e
  return out

def edges_of_grid(d):
 return tuple([(u,u+1) for u in range(d*d) if u%d<d-1]+[(u,u+d) for u in range(d*(d-1))])

def matchings_full(edges,count):
 out=[]
 for combination in itertools.combinations(edges,count):
  flat=[a for e in combination for a in e]
  if len(set(flat))==2*count:out.append(tuple(sorted(combination)))
 return out

def random_matchings(edges,count,n,seed):
 rng=random.Random(seed);sample=set()
 for _ in range(n*50):
  seq=list(edges);rng.shuffle(seq)
  flat=set();chosen=[]
  for u,v in seq:
   if u not in flat and v not in flat:
    chosen.append((u,v));flat.update((u,v))
   if len(chosen)==count:break
  if len(chosen)==count:sample.add(tuple(sorted(chosen)))
  if len(sample)>=n:break
 return sorted(sample)

def probs(code,bank,p,r):
 from functools import lru_cache
 # Efficient one-bank exact P(s,logical) calculated by mechanism convolution.
 M=code.m;N=1<<(M+1);idx=np.arange(N,dtype=np.int64)
 mask=[]
 ls=set(map(int,code.logical_x))
 for q,checks in enumerate(code.column_checks):
  m=sum(1<<int(v) for v in checks)
  if q in ls:m|=1<<M
  mask.append(m)
 covered=set(v for e in bank for v in e)
 single=(p-r)/(1-2*r)
 P=np.zeros(N);P[0]=1
 for q in range(code.n):
  t=single if q in covered else p
  P=(1-t)*P+t*P[idx^mask[q]]
 for u,v in bank:
  P=(1-r)*P+r*P[idx^(mask[u]^mask[v])]
 return P.reshape(2,1<<M).T

def headroom(tab):
 src=np.einsum('k,ksl->sl',PI0,tab)
 dst=np.einsum('k,ksl->sl',TEST,tab)
 srclass=src[:,1]>src[:,0]
 target_opt=np.min(dst,axis=1).sum()
 src_on_target=dst[np.arange(len(dst)),1-srclass].sum()
 return 100*(src_on_target-target_opt),100*target_opt,100*src_on_target

def screen(d,p,r,n_candidates,seed,minimum_pairs=None):
 start=time.monotonic();code=SurfaceCode(d);edges=edges_of_grid(d)
 count=minimum_pairs if minimum_pairs else (3 if d==3 else max(5,int(.30*code.n)))
 matchings=matchings_full(edges,count) if d==3 else random_matchings(edges,count,n_candidates,seed)
 print('MATCHINGS',d,count,len(matchings),flush=True)
 laws=[probs(code,m,p,r) for m in matchings]
 # Physically identical individual check response can be checked directly
 # from complete joint tables, before fitting any neural model.
 checkstates=np.arange(1<<code.m)
 signatures=[]
 for pr in laws:
  ss=pr.sum(axis=1)
  moments=[np.dot(ss,((checkstates>>j)&1)) for j in range(code.m)]
  signatures.append(tuple(round(float(v),11) for v in moments))
 alias=defaultdict(list)
 for i,sg in enumerate(signatures):alias[sg].append(i)
 candidates=[]
 for group in alias.values():
  if len(group)<2:continue
  # Only two rare/common lists need to be aliased; other environments can
  # have distinct physical responses. Sweep a controlled number of alternatives.
  for i,j in itertools.permutations(group,2):
   rng=np.random.default_rng(seed*101+i*17+j)
   others=[k for k in range(len(laws)) if k not in (i,j)]
   if len(others)>15:others=rng.choice(others,size=15,replace=False).tolist()
   for k in others[::max(1,len(others)//5)]:
    h=next((v for v in others if v!=k),None)
    if h is None:continue
    H,optimal,src=headroom(np.stack([laws[a] for a in (i,j,k,h)]))
    if H>0:candidates.append((H,optimal,src,i,j,k,h))
 candidates.sort(reverse=True)
 print('ALIAS_GROUPS',len(alias),'max_group',max(map(len,alias.values())),
       'candidate_count',len(candidates),'seconds',round(time.monotonic()-start,2),flush=True)
 return dict(d=d,p=p,r=r,pair_count=count,seed=seed,n_candidates=n_candidates,
    total_matchings=len(matchings),alias_group_count=len(alias),candidate_count=len(candidates),
    top=[{'regret_pp':float(v[0]),'target_Bayes_pct':float(v[1]),'source_on_target_pct':float(v[2]),
          'indices':list(v[3:]),'banks':[matchings[z] for z in v[3:]],
          'physical_SHA256':SpecChannel(code,[matchings[z] for z in v[3:]],p,r).digest} for v in candidates[:20]])

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--distances',type=int,nargs='+',default=[3,5]);p.add_argument('--p',type=float,default=.14);p.add_argument('--r',type=float,default=.13);p.add_argument('--n-candidates',type=int,default=100);p.add_argument('--seed',type=int,default=8123);p.add_argument('--out',required=True)
 a=p.parse_args();out=[]
 for d in a.distances:
  z=screen(d,a.p,a.r,a.n_candidates,a.seed);out.append(z)
  print('TOP',d,z['top'][:2],flush=True)
 Path(a.out).write_text(json.dumps(out,indent=2))
