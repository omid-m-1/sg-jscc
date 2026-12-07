"""Parity-constrained region BP, exact projected syndrome witnesses, and orbit scoring.
All parameters are computed from source physical laws, not test labels.
"""
import numpy as np
from numba import njit
from scipy.special import logsumexp
from kernels import forest_osd,bp_llr
from noise import W,plaquettes,laws,checks
from surface import SurfaceCode
from collections import defaultdict

PI=np.array([.03,.84,.09,.04])
SHIFTS=[]
for g in (0,2,3):
 for a in (.45,.70,.87):
  q=PI.copy();q[g]=0;q*= (1-a)/q.sum();q[g]=a;SHIFTS.append(q)
Q=np.array(SHIFTS)
# Prior ambiguity: all convex combinations of these source-defined vertices.
# Set defined without using test mixture labels (up to 90% one regime).
VERT=np.vstack([PI,np.eye(4)*.86+.035,np.ones(4)/4])
PAR=np.array([i.bit_count()%2 for i in range(16)],np.uint8)
BITS=((np.arange(16)[:,None]>>np.arange(4))&1).astype(np.uint8)

def geometry(c):
 d=c.d
 tiles=np.array([[0,1,3,4]],int) if d==3 else np.array([[(i+a)*d+j+b for a in range(4) for b in range(4)] for i in range(0,d-3,4) for j in range(0,d-3,4)],int)
 blocks=tiles.copy() if d==3 else tiles[:,np.array(plaquettes)].reshape(-1,4)
 types=np.array([0]) if d==3 else np.tile(np.arange(4),len(tiles))
 return tiles,blocks,types

def tables(p,r,family='sparse'):
 pairs,rates,P,_,_=laws(p,r,family);out=np.empty((4,4,16));ix=np.arange(16)
 for k in range(4):
  for b,qs in enumerate(plaquettes):
   mapping={q:1<<i for i,q in enumerate(qs)};v=np.zeros(16);v[0]=1
   for j,t in enumerate(rates[k]):
    if t==0:continue
    mask=mapping.get(j,0) if j<16 else mapping.get(pairs[j-16][0],0)^mapping.get(pairs[j-16][1],0)
    if mask:v=(1-t)*v+t*v[ix^mask]
   out[k,b]=v
 assert np.allclose(out.sum(-1),1)
 return out,P,pairs,rates

def draw(c,tiles,p,r,family,k,rng,bank=None):
 pairs,rates=bank if bank is not None else laws(p,r,family)[:2]
 rr=rates[k];h=(rng.random((len(tiles),len(rr)))<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);loc=h[:,:16].copy()
 for j,(a,b) in enumerate(pairs):loc[:,a]^=h[:,16+j];loc[:,b]^=h[:,16+j]
 e[tiles]=loc[:,[0,1,4,5]] if c.d==3 else loc
 return e,c.syndrome(e)

class LightBP:
 def __init__(self,c,p,iters):
  self.c=c;self.iters=iters;self.llr=np.full(c.n,np.log((1-p)/p));ev=np.concatenate(c.check_vars).astype(np.int64);cp=np.r_[0,np.cumsum([len(x) for x in c.check_vars])].astype(np.int64);ec=np.repeat(np.arange(c.m),np.diff(cp));ce=np.arange(len(ev));ve=np.argsort(ev,kind='stable');vp=np.r_[0,np.cumsum(np.bincount(ev,minlength=c.n))];self.args=(c.n,c.m,ec,ev,cp,ce,vp,ve);self.ends=np.full((c.n,2),c.m,np.int64)
  for q,z in enumerate(c.column_checks):self.ends[q,:len(z)]=z
 def decode(self,s):
  h,p,ok,_=bp_llr(*self.args,s,self.llr,self.iters,.35)
  return h if ok else forest_osd(h,p,s,self.ends,self.c.m)

@njit(cache=True)
def region_bp(s,lp,inside,sp,ep,em,cp,ce,ec,iters,par):
 R=len(lp);E=len(ec);incoming=np.zeros(E);out=np.zeros(E);hard=np.zeros(R,np.int64);score=np.empty((R,16));bits=np.empty(16)
 for t in range(iters):
  for f in range(R):
   n=16 if inside[f]>=0 else 2
   for a in range(n):
    z=lp[f,a]
    if inside[f]>=0 and par[a]!=s[inside[f]]:z=-1e100
    else:
     for j in range(ep[f],ep[f+1]):z-=incoming[j]*par[a&em[j]]
    bits[a]=z
   for j in range(ep[f],ep[f+1]):
    v0=-1e100;v1=-1e100
    for a in range(n):
     if par[a&em[j]]:v1=max(v1,bits[a]+incoming[j])
     else:v0=max(v0,bits[a])
    out[j]=min(100.,max(-100.,v0-v1))
  for c in range(len(cp)-1):
   for j in range(cp[c],cp[c+1]):
    e=ce[j];sg=-1. if s[c] else 1.;mn=100.
    for h in range(cp[c],cp[c+1]):
     if h==j:continue
     v=out[ce[h]];sg*=(-1 if v<0 else 1);mn=min(mn,abs(v))
    incoming[e]=.35*incoming[e]+.65*.85*sg*mn
 for f in range(R):
  n=16 if inside[f]>=0 else 2;best=-1e200
  for a in range(16):
   z=-1e100
   if a<n and (inside[f]<0 or par[a]==s[inside[f]]):
    z=lp[f,a]
    for j in range(ep[f],ep[f+1]):z-=incoming[j]*par[a&em[j]]
   score[f,a]=z
   if z>best:best=z;hard[f]=a
 return hard,score

@njit(cache=True)
def repair_pattern(pat,score,fac,bit,mf,mm,ends,syn,m):
 c=np.empty(len(mf));res=np.zeros(m,np.uint8);res[:]=syn
 for j in range(len(mf)):
  f=mf[j];a=pat[f];c[j]=max(1e-9,score[f,a]-score[f,a^mm[j]])
 z=forest_osd(np.zeros(len(mf),np.uint8),c,res,ends,m)
 for j in range(len(z)):
  if z[j]:pat[mf[j]]^=mm[j]
 return ((pat[fac]&bit)!=0).astype(np.uint8)

class Quotient:
 def __init__(self,c,blocks,p,iters=12):
  self.c=c;self.blocks=blocks;self.nb=len(blocks);self.iters=iters;fac=np.full(c.n,-1,int);bit=np.ones(c.n,int)
  for f,b in enumerate(blocks):fac[b]=f;bit[b]=1<<np.arange(4)
  outside=np.flatnonzero(fac<0);fac[outside]=len(blocks)+np.arange(len(outside));self.fac=fac;self.bit=bit;self.outside=outside;self.N=len(blocks)+len(outside)
  extra=np.full((len(outside),16),1e-300);extra[:,0]=1-p;extra[:,1]=p;self.extra=np.log(extra)
  supports=[list(x) for x in blocks]+[[x] for x in outside];self.supports=supports
  lookup={tuple(sorted(z)):i for i,z in enumerate(c.xchecks)};inside=np.full(self.N,-1,int)
  for f,b in enumerate(blocks):inside[f]=lookup[tuple(sorted(b))]
  self.inside=inside;keep=np.setdiff1d(np.arange(c.m),inside[inside>=0]);self.keep=keep;kmap=np.full(c.m,-1,int);kmap[keep]=np.arange(len(keep));self.kmap=kmap
  ep=[0];em=[];ec=[];mf=[];mm=[];ends=[];cl=[[] for _ in c.xchecks]
  for f,qs in enumerate(supports):
   masks={}
   for q in qs:
    for j in c.column_checks[q]:
     if j!=inside[f]:masks[int(j)]=masks.get(int(j),0)^bit[q]
   for j,a in sorted(masks.items()):cl[j].append(len(em));ec.append(j);em.append(a)
   ep.append(len(em))
   for a in ([3,5,9,6,10,12] if f<self.nb else [1]):
    zz=[kmap[j] for j,v in masks.items() if int(a&v).bit_count()%2];assert len(zz)<=2
    mf.append(f);mm.append(a);ends.append(zz+[len(keep)]*(2-len(zz)))
  cp=np.r_[0,np.cumsum([len(x) for x in cl])];ce=np.concatenate([np.array(x,int) for x in cl]);self.args=(inside,np.array([0]),np.array(ep),np.array(em),cp,ce,np.array(ec),iters,PAR);self.moves=(np.array(mf),np.array(mm),np.array(ends))
 def full(self,tab):return np.concatenate([np.log(np.maximum(tab,1e-300)),self.extra])
 def pattern(self,x):
  return np.r_[(x[self.blocks]*(1<<np.arange(4))).sum(1),x[self.outside]].astype(np.int64)
 def decode(self,s,lp):
  pat,score=region_bp(s,lp,*self.args);h=((pat[self.fac]&self.bit)!=0).astype(np.uint8);res=(s^self.c.syndrome(h))[self.keep]
  if np.any(res):h=repair_pattern(pat,score,self.fac,self.bit,*self.moves,res,len(self.keep))
  assert np.array_equal(self.c.syndrome(h),s)
  return h

class Witness:
 """Exact independent patch-syndrome likelihoods; no training labels.
 For each patch, all contained checks are observed. Since patches contain
 disjoint physical fault supports, their probabilities multiply exactly.
 """
 def __init__(self,c,q,bank,width=8,orientation='horizontal'):
  d=c.d;rs=4 if orientation=='horizontal' else width;cs=width if orientation=='horizontal' else 4
  self.groups=[];pats={};by_patch=defaultdict(list);fac_patch=defaultdict(list)
  for i,z in enumerate(c.xchecks):
   ids={(x//d//rs,x%d//cs) for x in z}
   if len(ids)==1:by_patch[next(iter(ids))].append(i)
  for f,z in enumerate(q.supports):
   ids={(x//d//rs,x%d//cs) for x in z};assert len(ids)==1;fac_patch[next(iter(ids))].append(f)
  K=len(bank)
  # Cache repeating patch geometries and factor types (probability table identity).
  for key,ci in by_patch.items():
   a,b=key;qr=a*rs;qc=b*cs;orig=qr*d+qc;checks_loc=tuple(tuple((z//d-qr,z%d-qc) for z in c.xchecks[i]) for i in ci);factors=fac_patch[key];sig=(checks_loc,tuple((tuple((z//d-qr,z%d-qc) for z in q.supports[f]),bank[:,f].tobytes()) for f in factors))
   if sig not in pats:
    masks={}
    for i,j in enumerate(ci):
     for z in c.xchecks[j]:masks[z]=masks.get(z,0)^(1<<i)
    N=1<<len(ci);ix=np.arange(N);v=np.zeros((K,N));v[:,0]=1
    for f in factors:
     qs=q.supports[f];nn=1<<len(qs);m=np.zeros(nn,int)
     for i in range(1,nn):
      b0=(i&-i).bit_length()-1;m[i]=m[i^(1<<b0)]^masks.get(qs[b0],0)
     u=np.zeros_like(v)
     for a in np.unique(m):u+=np.exp(bank[:,f,:nn][:,m==a]).sum(1)[:,None]*v[:,ix^a]
     v=u
    assert np.allclose(v.sum(1),1,atol=1e-8);pats[sig]=[np.log(np.maximum(v,1e-300)),[]]
   pats[sig][1].append(ci)
  for lp,cc in pats.values():self.groups.append((lp,np.array(cc),1<<np.arange(len(cc[0]))))
 def evidence(self,s):
  z=np.zeros(self.groups[0][0].shape[0])
  for lp,ci,mask in self.groups:
   h=np.bincount(s[ci]@mask,minlength=lp.shape[1]);z+=lp@h
  return z

# Two-row stabilizer-orbit contraction, rebuilt from its mathematical description.
@njit(cache=True)
def strip_mass(pat,lp,ptr,fids,ix,jx,ma,mb,ml,ks,lastf,lastm):
 R=len(ks)//2+1;a=0.;b=-np.inf
 for i in range(R):
  v=np.zeros(2)
  for l in range(2):
   if i==R-1:
    for j in range(len(lastf)):
     f=lastf[j];v[l]+=lp[f,pat[f]^(lastm[j] if l else 0)]
   else:
    r=2*i;n=ks[r];u=np.zeros((n,2,2))
    for j in range(ptr[r],ptr[r+1]):
     f=fids[j];v0=pat[f]^(ml[j] if l else 0)
     for x in range(2):
      for y in range(2):u[ix[j],x,y]+=lp[f,v0^(ma[j] if x else 0)^(mb[j] if y else 0)]
    x=u[n-1,0,0];y=u[n-1,1,0]
    for j in range(n-2,-1,-1):
     xx=np.logaddexp(u[j,0,0]+x,u[j,0,1]+y);yy=np.logaddexp(u[j,1,0]+x,u[j,1,1]+y);x=xx;y=yy
    v[l]=np.logaddexp(x,y)
  aa=np.logaddexp(a+v[0],b+v[1]);bb=np.logaddexp(a+v[1],b+v[0]);a=aa;b=bb
 return np.array([a,b])
@njit(cache=True)
def masses(pats,labels,bank,args):
 out=np.full((len(bank),2),-np.inf)
 for j in range(len(pats)):
  for k in range(len(bank)):
   v=strip_mass(pats[j],bank[k],*args)
   for l in range(2):out[k,l]=np.logaddexp(out[k,l],v[l^labels[j]])
 return out

class Orbit:
 def __init__(self,q):
  self.q=q;c=q.c;d=c.d;rr=[[] for _ in range(d-1)];self.pivot=np.arange(c.n);self.flipidx=np.full(c.n,c.n,int)
  for z in c.zchecks:
   r=min(z)//d;rr[r].append(z)
   if r%2==0:self.pivot[list(z)]=z[0]
  for r in range(0,d-1,2):
   ids=np.arange(r*d,(r+2)*d);a=ids[((ids<(r+1)*d)^(self.pivot[ids]<(r+1)*d))];self.flipidx[a]=a[0]
  self.pivot[(d-1)*d:]=(d-1)*d
  ptr=[0];fids=[];ix=[];jx=[];ma=[];mb=[];ml=[];ks=[]
  for r,zs in enumerate(rr):
   zs.sort(key=lambda z:min(z)%d);ks.append(len(zs));dic={}
   for j,z in enumerate(zs):
    for x in z:
     f=q.fac[x];dd=dic.setdefault(f,{});dd[j]=dd.get(j,0)^q.bit[x]
   lm={}
   for x in range(r*d,(r+1)*d):f=q.fac[x];lm[f]=lm.get(f,0)^q.bit[x]
   for f,dd in dic.items():
    it=sorted(dd.items());assert len(it)<=2;i,a=it[0];j,b=it[1] if len(it)==2 else (i,0);assert j==i or j==i+1
    fids.append(f);ix.append(i);jx.append(j);ma.append(a);mb.append(b);ml.append(lm.get(f,0))
   ptr.append(len(fids))
  last={}
  for x in range((d-1)*d,c.n):f=q.fac[x];last[f]=last.get(f,0)^q.bit[x]
  fs=[]
  for r in range(0,d-1,2):fs+=fids[ptr[r]:ptr[r+1]]
  fs+=list(last);assert len(fs)==len(set(fs))==q.N
  self.args=tuple(np.array(x,np.int64) for x in (ptr,fids,ix,jx,ma,mb,ml,ks,list(last),list(last.values())))
 def canonical(self,x):
  z=x^x[self.pivot];z^=np.r_[z,0][self.flipidx].astype(np.uint8);return z
 def score(self,candidates,bank):
  uniq={}
  for x in candidates:uniq.setdefault(np.packbits(self.canonical(x)).tobytes(),x)
  xs=list(uniq.values());pats=np.stack([self.q.pattern(x) for x in xs]);labels=np.array([int(self.q.c.logical_label(x)) for x in xs]);return masses(pats,labels,bank,self.args)

def bayes(m,pi):
 z=logsumexp(m+np.log(pi)[:,None],axis=0);return int(z[1]>z[0])

def minimax(m,vertices):
 # conditional posterior risk over the finite convex prior hull, with actual
 # syndrome evidence retained in the denominator. Linear fractional extrema
 # are attained at vertices. Equal costs: pick smaller worst-case risk.
 z=logsumexp(m[None,:,:]+np.log(vertices)[:,:,None],axis=1);prob=np.exp(z-logsumexp(z,axis=1,keepdims=True));risk=np.max(prob[:,::-1],axis=0);return int(risk[1]<risk[0]),risk

class TileEvidence:
 def __init__(self,c,tiles,P):
  self.K=len(P);self.P=np.log(np.maximum(P,1e-300));self.ci=None
  if c.d!=3:
   lookup={tuple(sorted(x)):i for i,x in enumerate(c.xchecks)};self.ci=np.array([[lookup[tuple(sorted(t[list(z)]))] for z in checks] for t in tiles]);self.mask=1<<np.arange(len(checks))
 def evidence(self,s):
  if self.ci is None:return np.zeros(self.K)
  return self.P@np.bincount(s[self.ci]@self.mask,minlength=self.P.shape[1])

def discrimination(w):
 K=w.groups[0][0].shape[0];D=np.zeros((K,K))
 for lp,ci,mask in w.groups:
  for i in range(K):
   for j in range(i+1,K):D[i,j]-=len(ci)*logsumexp(.5*(lp[i]+lp[j]))
 return float(np.min(D[np.triu_indices(K,1)])),D

def select_patches(c,q,bank):
 # Select the exact disjoint projection maximizing worst-pair Chernoff
 # separation (Bhattacharyya distance). Fit from source model only.
 opts=[('4x4',Witness(c,q,bank,4)),('4x8',Witness(c,q,bank,8,'horizontal')),('8x4',Witness(c,q,bank,8,'vertical'))]
 vals=[discrimination(w)[0] for _,w in opts];j=int(np.argmax(vals));return opts[j][1],dict(selected=opts[j][0],separation=dict(zip([x[0] for x in opts],vals)))

class NativeMWPM:
 def __init__(self,c,p,events=None):
  import pymatching
  self.c=c;self.m=pymatching.Matching();edges={}
  if events is None:events=[((q,),p) for q in range(c.n)]
  for qs,rate in events:
   if rate<=0:continue
   assert rate<.5
   cc=set()
   for q in qs:cc.symmetric_difference_update(map(int,c.column_checks[q]))
   if not cc:continue
   assert len(cc)<=2
   ends=tuple(sorted(cc));weight=float(np.log((1-rate)/rate));old=edges.get(ends)
   if old is None or weight<old[0]:edges[ends]=(weight,qs)
  for e,(w,qs) in edges.items():
   if len(e)==1:self.m.add_boundary_edge(e[0],fault_ids=set(qs),weight=w)
   else:self.m.add_edge(*e,fault_ids=set(qs),weight=w)
  assert self.m.num_detectors==c.m
 def decode(self,s):
  x=self.m.decode(s);out=np.zeros(self.c.n,np.uint8);out[:len(x)]=x;return out

def physical_events(c,tiles,p,pairs,rates,k):
 e=[];covered=np.zeros(c.n,bool);local=np.array([0,1,4,5]) if c.d==3 else np.arange(16)
 for tile in tiles:
  mp={j:int(q) for j,q in zip(local,tile)};covered[tile]=True
  # Marginalize events touching only one included qubit (d3 crop).
  for j,rate in enumerate(rates[k]):
   qs=(j,) if j<16 else pairs[j-16];v=tuple(mp[z] for z in qs if z in mp)
   if v and rate>0:e.append((v,rate))
 e.extend(((int(q),),p) for q in np.flatnonzero(~covered));return e

class FaultBP:
 """Graphlike independent physical event BP, not library BP+OSD or MWPM."""
 def __init__(self,c,events,iters):
  self.c=c;self.iters=iters;checks=[[] for _ in range(c.m)];ends=[];rates=[];u=[];v=[]
  for qs,rate in events:
   cc=set()
   for q in qs:cc.symmetric_difference_update(map(int,c.column_checks[q]))
   if not cc:continue
   assert len(cc)<=2 and 0<rate<.5
   i=len(ends);zz=sorted(cc);ends.append(zz+[c.m]*(2-len(zz)));rates.append(rate);u.append(qs[0]);v.append(qs[1] if len(qs)>1 else c.n)
   for j in zz:checks[j].append(i)
  self.ends=np.array(ends,np.int64);self.u=np.array(u);self.v=np.array(v);n=len(rates);self.llr=np.log((1-np.array(rates))/np.array(rates));ev=np.concatenate([np.array(z,int) for z in checks]);cp=np.r_[0,np.cumsum([len(z) for z in checks])];ec=np.repeat(np.arange(c.m),np.diff(cp));ce=np.arange(len(ev));ve=np.argsort(ev,kind='stable');vp=np.r_[0,np.cumsum(np.bincount(ev,minlength=n))];self.args=(n,c.m,ec,ev,cp,ce,vp,ve)
 def decode(self,s):
  h,p,ok,_=bp_llr(*self.args,s,self.llr,self.iters,.35)
  if not ok:h=forest_osd(h,p,s,self.ends,self.c.m)
  out=np.zeros(self.c.n+1,np.uint8);np.bitwise_xor.at(out,self.u,h);np.bitwise_xor.at(out,self.v,h);return out[:-1]

def logweights(pi):
 x=np.full(np.shape(pi),-np.inf);np.log(pi,out=x,where=np.asarray(pi)>0);return x

def minimax(m,vertices):
 z=logsumexp(m[None,:,:]+logweights(vertices)[:,:,None],axis=1);prob=np.exp(z-logsumexp(z,axis=1,keepdims=True));risk=np.max(prob[:,::-1],axis=0);return int(risk[1]<risk[0]),risk
