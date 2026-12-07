import argparse,time,json
from pathlib import Path
import numpy as np
from numba import njit
from scipy.special import logsumexp
from local import laws,plaquettes,W,PI0
from surface import SurfaceCode
from scalable import FastBP,forest_osd
from joint_local import JointDecoder
from disagreement import fit
from mwpm_control import MWPM

@njit(cache=True)
def quotient(s,blocks,inside,cp,eq,vp,ve,single,tab,group,moves,iters,mode,p):
 n=len(vp)-1;m=len(s);nb=len(blocks);E=len(eq);r=np.zeros(E);qmsg=np.zeros(E);agg=np.zeros(n);out=np.zeros(n);h=np.zeros(n,np.uint8);llr=np.log((1-p)/p)
 bits=np.empty((16,4),np.int64);parity=np.zeros(16,np.int64);cost=np.zeros(len(moves));mm=np.empty((4,2))
 for a in range(16):
  for u in range(4):bits[a,u]=(a>>u)&1;parity[a]^=bits[a,u]
 for step in range(iters):
  for v in range(n):
   z=0.
   for j in range(vp[v],vp[v+1]):z+=r[ve[j]]
   agg[v]=z
  for b in range(nb):
   z=inside[b];mm[:,:]=-1e100
   for a in range(16):
    if parity[a]!=s[z]:continue
    v=tab[b,a]
    for u in range(4):v-=bits[a,u]*agg[blocks[b,u]]
    for u in range(4):
     k=bits[a,u];w=v+k*agg[blocks[b,u]]
     if mode==1:mm[u,k]=np.logaddexp(mm[u,k],w)
     else:mm[u,k]=max(mm[u,k],w)
   for u in range(4):out[blocks[b,u]]=mm[u,0]-mm[u,1]
  for v in single:out[v]=llr
  for i in range(E):qmsg[i]=out[eq[i]]+agg[eq[i]]-r[i]
  for c in range(m):
   for i in range(cp[c],cp[c+1]):
    sign=-1. if s[c] else 1.;mn=1e6
    for j in range(cp[c],cp[c+1]):
     if i==j:continue
     a=qmsg[j];sign*=(-1. if a<0 else 1.);mn=min(mn,abs(a))
    r[i]=.35*r[i]+.65*sign*mn*.85
 for v in range(n):
  z=0.
  for j in range(vp[v],vp[v+1]):z+=r[ve[j]]
  agg[v]=z
 j=0
 for b in range(nb):
  best=-1e100;pat=0
  for a in range(16):
   if parity[a]!=s[inside[b]]:continue
   v=tab[b,a]
   for u in range(4):v-=bits[a,u]*agg[blocks[b,u]]
   if v>best:best=v;pat=a
  for u in range(4):h[blocks[b,u]]=bits[pat,u]
  for u in range(4):
   for v in range(u+1,4):
    alt=pat^(1<<u)^(1<<v)
    z=tab[b,pat]-tab[b,alt]
    if mode==2:
     z=-1e100
     for k in range(group.shape[0]):z=max(z,group[k,b,pat]-group[k,b,alt])
    z+=(bits[alt,u]-bits[pat,u])*agg[blocks[b,u]]+(bits[alt,v]-bits[pat,v])*agg[blocks[b,v]]
    cost[j]=max(1e-9,z);j+=1
 for v in single:h[v]=(llr+agg[v])<0;cost[j]=max(1e-9,abs(llr+agg[v]));j+=1
 return h,cost,np.abs(out+agg)

@njit(cache=True)
def repair(h,cost,ends,moves,res,m):
 z=forest_osd(np.zeros(len(moves),np.uint8),cost,res,ends,m)
 for i in range(len(z)):
  if z[i]:
   h[moves[i,0]]^=1
   if moves[i,1]>=0:h[moves[i,1]]^=1
 return h
class Quotient:
 def __init__(self,c,blocks,p,iters):
  self.c=c;self.p=p;self.iters=iters
  lookup={tuple(sorted(v)):i for i,v in enumerate(c.xchecks)};inside=np.array([lookup[tuple(sorted(b))] for b in blocks]);mask=np.ones(c.m,bool);mask[inside]=False;self.keep=np.flatnonzero(mask);lookup2=np.full(c.m,-1,int);lookup2[self.keep]=np.arange(len(self.keep));m=len(self.keep)
  ext=[list(lookup2[a] for a in cc if mask[a]) for cc in c.column_checks];single=np.setdiff1d(np.arange(c.n),blocks.ravel());cp=[0];eq=[]
  for a in range(c.m):
   if mask[a]:eq.extend(c.xchecks[a])
   cp.append(len(eq))
  eq=np.array(eq);ve=np.argsort(eq,kind='stable');vp=np.r_[0,np.cumsum(np.bincount(eq,minlength=c.n))];moves=[];ends=[]
  for b in blocks:
   for u in range(4):
    for v in range(u+1,4):
     a1,a2=b[u],b[v];e=sorted(set(ext[a1])^set(ext[a2]));assert len(e)<=2;ends.append(e+[m]*(2-len(e)));moves.append([a1,a2])
  for a in single:
   e=ext[a];assert len(e)<=2;ends.append(e+[m]*(2-len(e)));moves.append([a,-1])
  self.ends=np.array(ends);self.moves=np.array(moves);self.args=(blocks,inside,np.array(cp),eq,vp,ve,single)
 def one(self,s,tab,group,mode):
  h,cost,_=quotient(s,*self.args,tab,group,self.moves,self.iters,mode,self.p);res=(self.c.syndrome(h)^s)[self.keep];h=repair(h,cost,self.ends,self.moves,res,len(self.keep));assert np.array_equal(self.c.syndrome(h),s);return h

def run(d,seed,n,out,p=.08,r=.07,rt=.079,iters=12):
 t=time.monotonic();c=SurfaceCode(d);pairs,P,M,models,_=fit(p,r,seed,8);_,rates,_,_,_=laws(p,rt,'sparse')
 if d==3:tiles=np.array([[0,1,3,4]]);blocks=tiles.copy();btypes=np.array([0]);small=True
 else:
  tiles=np.array([[(i+a)*d+j+b for a in range(W) for b in range(W)] for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)],int);blocks=tiles[:,np.array(plaquettes)].reshape(-1,4);btypes=np.tile(np.arange(4),len(tiles));small=False
 base=FastBP(c,np.full(c.n,p),iters);dec=JointDecoder(c,blocks,p,iters,0);quo=Quotient(c,blocks,p,iters)
 group=np.log(np.maximum(M[:,btypes],1e-15));balanced=M.mean(0);fixed={k:v[btypes] for k,v in models.items() if k in ['Fixed ERM','Fixed balanced','Fixed KL-DRO','Fixed SR-DRO','Fixed SR-DRO+excess','Fixed reach-KL+excess']}
 par=np.array([a.bit_count()%2 for a in range(16)]);lp=np.log(np.maximum(M,1e-15));reg=lp.copy()
 for b in range(2):reg[:,:,par==b]=lp[:,:,par==b]-np.max(lp[:,:,par==b],axis=-1,keepdims=True)
 env=reg.min(0);env-=logsumexp(env,axis=-1,keepdims=True)
 tabs={'Quotient balanced':(np.log(balanced[btypes]),0),'Quotient sum-product':(np.log(balanced[btypes]),1),'Quotient robust envelope':(env[btypes],0),'Quotient robust transfer':(np.log(balanced[btypes]),2)}
 rng=np.random.default_rng(seed+2873000);groups=[]
 if Path(out).exists():
  old=json.loads(Path(out).read_text());assert (old["d"],old["seed"],old["n"],old["p"],old["r"],old["rt"])==(d,seed,n,p,r,rt);groups=old["groups"]
  for k in range(len(groups)):
   rr=rates[np.full(len(tiles),k)]
   for i in range(n):rng.random(rr.shape);rng.random(c.n)
 mw=MWPM(c) if d<=19 else None
 for k in range(len(groups),4):
  rr=rates[np.full(len(tiles),k)];rows=[]
  for i in range(n):
   h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);loc=h[:,:16].copy()
   for j,(a,b) in enumerate(pairs):loc[:,a]^=h[:,16+j];loc[:,b]^=h[:,16+j]
   e[tiles]=loc[:,[0,1,4,5]] if small else loc;s=c.syndrome(e);y=int(c.logical_label(e));ans={}
   def rec(k,x):
    assert np.array_equal(c.syndrome(x),s);ans[k]=int(c.logical_label(x))^y
   rec('BP+OSD0',base.decode(s))
   if mw is not None:rec("MWPM",mw.decode(s))
   for name,v in fixed.items():rec(name,dec.one(s,v))
   for name,(v,mode) in tabs.items():rec(name,quo.one(s,v,group,mode))
   rows.append(ans)
  groups.append(rows);Path(out).write_text(json.dumps(dict(d=d,seed=seed,n=n,p=p,r=r,rt=rt,groups=groups,seconds=time.monotonic()-t)));print('DONE GROUP',d,seed,k,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--d',type=int,required=True);a.add_argument('--seed',type=int,required=True);a.add_argument('--n',type=int,default=100);a.add_argument('--out',required=True);a.add_argument('--p',type=float,default=.08);a.add_argument('--r',type=float,default=.07);a.add_argument('--rt',type=float,default=.079);v=a.parse_args();run(v.d,v.seed,v.n,v.out,v.p,v.r,v.rt)
