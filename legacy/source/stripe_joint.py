"""Exact conditional coset contraction in disjoint two-row strips.
Exact only within the chosen subgroup, not full global maximum likelihood.
"""
import numpy as np
from numba import njit
@njit(cache=True)
def tables_for_row(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,r,k,logical):
 u=np.zeros((k,2,2))
 for z in range(ptr[r],ptr[r+1]):
  f=fids[z];v=pattern[f];i=ix[z]
  for a in range(2):
   for b in range(2):
    mask=(ma[z] if a else 0)^(mb[z] if b else 0)^(ml[z] if logical else 0)
    u[i,a,b]+=lp[f,v^mask]-lp[f,v]
 return u
@njit(cache=True)
def chain(u):
 k=len(u);best=np.zeros((k,2));mass=np.zeros((k,2));nxt=np.zeros((k,2),np.int64)
 for a in range(2):best[k-1,a]=mass[k-1,a]=u[k-1,a,0]
 for i in range(k-2,-1,-1):
  for a in range(2):
   v0=u[i,a,0]+best[i+1,0];v1=u[i,a,1]+best[i+1,1];nxt[i,a]=int(v1>v0);best[i,a]=max(v0,v1)
   mass[i,a]=np.logaddexp(u[i,a,0]+mass[i+1,0],u[i,a,1]+mass[i+1,1])
 state=np.zeros(k,np.int64);state[0]=int(best[0,1]>best[0,0])
 for i in range(k-1):state[i+1]=nxt[i,state[i]]
 return max(best[0,0],best[0,1]),np.logaddexp(mass[0,0],mass[0,1]),state
@njit(cache=True)
def apply(pattern,ptr,fids,ix,jx,ma,mb,ml,r,state,logical):
 for z in range(ptr[r],ptr[r+1]):
  pattern[fids[z]]^=(ma[z] if state[ix[z]] else 0)^(mb[z] if state[jx[z]] else 0)^(ml[z] if logical else 0)
@njit(cache=True)
def optimize(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,ks,sweeps):
 for t in range(sweeps):
  for r in range(len(ks)):
   val,_,state=chain(tables_for_row(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],0))
   if val>1e-10:apply(pattern,ptr,fids,ix,jx,ma,mb,ml,r,state,0)
 return pattern
@njit(cache=True)
def contract(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,ks,lastf,lastm,use_mass):
 R=len(ks)//2+1;weights=np.zeros((R,2));maps=np.zeros((R,2));states=np.zeros((R-1,2,np.max(ks)),np.int64)
 for i in range(R-1):
  r=2*i
  for l in range(2):
   v,m,s=chain(tables_for_row(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],l));weights[i,l]=m;maps[i,l]=v;states[i,l,:ks[r]]=s
 for z in range(len(lastf)):
  f=lastf[z];v=pattern[f];w=lp[f,v^lastm[z]]-lp[f,v];weights[-1,1]+=w;maps[-1,1]+=w
 mass=np.array([0.,-1e100]);best=mass.copy();trace=np.zeros((R,2),np.int64)
 for i in range(R):
  n=np.empty(2);b=np.empty(2)
  for l in range(2):
   n[l]=np.logaddexp(mass[l]+weights[i,0],mass[l^1]+weights[i,1]);v0=best[l]+maps[i,0];v1=best[l^1]+maps[i,1];trace[i,l]=int(v1>v0);b[l]=max(v0,v1)
  mass=n;best=b
 l=int((mass[1]>mass[0]) if use_mass else (best[1]>best[0]));sel=l;chosen=np.empty(R,np.int64)
 for i in range(R-1,-1,-1):chosen[i]=trace[i,l];l^=chosen[i]
 for i in range(R-1):apply(pattern,ptr,fids,ix,jx,ma,mb,ml,2*i,states[i,chosen[i]],chosen[i])
 if chosen[-1]:
  for z in range(len(lastf)):pattern[lastf[z]]^=lastm[z]
 return pattern,mass[1]-mass[0],sel
@njit(cache=True)
def approximate(lp,pattern,nblocks):
 out=lp.copy()
 for f in range(nblocks):
  a=pattern[f];v=-1e100
  for m in (3,5,9):v=max(v,lp[f,a^m]+lp[f,a^(15^m)]-lp[f,a])
  out[f,a^15]=v
 return out
class Stripe:
 def __init__(self,c,blocks,p,table):
  self.c=c;self.blocks=blocks;self.nb=len(blocks);fac=np.full(c.n,-1,int);bit=np.ones(c.n,int)
  for j,b in enumerate(blocks):fac[b]=j;bit[b]=1<<np.arange(4)
  outside=np.flatnonzero(fac<0);fac[outside]=self.nb+np.arange(len(outside));self.fac=fac;self.bit=bit
  extra=np.full((len(outside),16),-1e100);extra[:,0]=np.log(1-p);extra[:,1]=np.log(p)
  self.lp=np.concatenate([np.log(np.maximum(table,1e-15)),extra]);self.N=len(self.lp)
  rr=[[] for _ in range(c.d-1)]
  for z in c.zchecks:rr[min(z)//c.d].append(z)
  ptr=[0];fids=[];ix=[];jx=[];ma=[];mb=[];ml=[];ks=[]
  for r,zs in enumerate(rr):
   zs.sort(key=lambda z:min(z)%c.d);ks.append(len(zs));dct={}
   for i,z in enumerate(zs):
    for q in z:
     f=fac[q];dic=dct.setdefault(f,{});dic[i]=dic.get(i,0)^bit[q]
   lm={}
   for q in range(r*c.d,(r+1)*c.d):f=fac[q];lm[f]=lm.get(f,0)^bit[q]
   for f,dic in dct.items():
    it=sorted(dic.items());assert len(it)<=2;i,a=it[0];j,b=it[1] if len(it)==2 else (i,0);assert j==i or j==i+1
    fids.append(f);ix.append(i);jx.append(j);ma.append(a);mb.append(b);ml.append(lm.get(f,0))
   ptr.append(len(fids))
  last={}
  for q in range((c.d-1)*c.d,c.n):f=fac[q];last[f]=last.get(f,0)^bit[q]
  self.args=tuple(np.array(a,np.int64) for a in (ptr,fids,ix,jx,ma,mb,ml,ks));self.last=(np.array(list(last),np.int64),np.array(list(last.values()),np.int64))
  fs=[]
  for r in range(0,c.d-1,2):fs+=fids[ptr[r]:ptr[r+1]]
  fs+=list(last);assert len(fs)==len(set(fs))==self.N
 def decode(self,h,s,sweeps=1,add=False,mass=True):
  pat=np.zeros(self.N,np.int64);np.bitwise_xor.at(pat,self.fac,self.bit*h.astype(np.int64));lp=approximate(self.lp,pat,self.nb) if add else self.lp
  pat=optimize(pat,lp,*self.args,sweeps);pat,margin,l=contract(pat,lp,*self.args,*self.last,mass)
  x=((pat[self.fac]&self.bit)!=0).astype(np.uint8);assert np.array_equal(self.c.syndrome(x),s)
  return x,margin

@njit(cache=True)
def conditional_mass(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,ks,lastf,lastm):
 # The returned two masses use absolute log probabilities (not relative scores).
 base=0.
 for f in range(len(pattern)):base+=lp[f,pattern[f]]
 mass=np.array([base,-1e100]);R=len(ks)//2
 for i in range(R):
  r=2*i;_,m0,_=chain(tables_for_row(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],0));_,m1,_=chain(tables_for_row(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],1))
  a=np.logaddexp(mass[0]+m0,mass[1]+m1);b=np.logaddexp(mass[1]+m0,mass[0]+m1);mass[0]=a;mass[1]=b
 w=0.
 for z in range(len(lastf)):
  f=lastf[z];v=pattern[f];w+=lp[f,v^lastm[z]]-lp[f,v]
 return np.array([np.logaddexp(mass[0],mass[1]+w),np.logaddexp(mass[1],mass[0]+w)])

@njit(cache=True)
def approximate_normalized(lp,pattern,nblocks):
 out=approximate(lp,pattern,nblocks)
 for f in range(nblocks):
  a=pattern[f];z0=-1e100;z1=-1e100
  for mask in (0,3,5,9,6,10,12,15):
   z0=np.logaddexp(z0,lp[f,a^mask]);z1=np.logaddexp(z1,out[f,a^mask])
  for mask in (0,3,5,9,6,10,12,15):out[f,a^mask]+=z0-z1
 return out

@njit(cache=True)
def conditional_mass_map(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,ks,lastf,lastm):
 base=0.
 for f in range(len(pattern)):base+=lp[f,pattern[f]]
 mass=np.array([base,-1e100]);best=mass.copy()
 for i in range(len(ks)//2):
  r=2*i;v0,m0,_=chain(tables_for_row(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],0));v1,m1,_=chain(tables_for_row(pattern,lp,ptr,fids,ix,jx,ma,mb,ml,r,ks[r],1))
  a=np.logaddexp(mass[0]+m0,mass[1]+m1);b=np.logaddexp(mass[1]+m0,mass[0]+m1);mass[0]=a;mass[1]=b
  a=max(best[0]+v0,best[1]+v1);b=max(best[1]+v0,best[0]+v1);best[0]=a;best[1]=b
 w=0.
 for z in range(len(lastf)):
  f=lastf[z];v=pattern[f];w+=lp[f,v^lastm[z]]-lp[f,v]
 return np.array([np.logaddexp(mass[0],mass[1]+w),np.logaddexp(mass[1],mass[0]+w)]),np.array([max(best[0],best[1]+w),max(best[1],best[0]+w)])
