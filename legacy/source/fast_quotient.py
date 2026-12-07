"""Unrolled max-log block update, identical mathematical objective."""
import numpy as np
from numba import njit
from quotient import Quotient,repair

@njit(cache=True,inline="always")
def maxlog_block(t,par,x0,x1,x2,x3):
 if par==0:
  a0=t[0]
  a3=t[3]-x0-x1
  a5=t[5]-x0-x2
  a6=t[6]-x1-x2
  a9=t[9]-x0-x3
  a10=t[10]-x1-x3
  a12=t[12]-x2-x3
  a15=t[15]-x0-x1-x2-x3
  m0=max(a0,a6,a10,a12)-max(a3+x0,a5+x0,a9+x0,a15+x0)
  m1=max(a0,a5,a9,a12)-max(a3+x1,a6+x1,a10+x1,a15+x1)
  m2=max(a0,a3,a9,a10)-max(a5+x2,a6+x2,a12+x2,a15+x2)
  m3=max(a0,a3,a5,a6)-max(a9+x3,a10+x3,a12+x3,a15+x3)
  return m0,m1,m2,m3
 else:
  a1=t[1]-x0
  a2=t[2]-x1
  a4=t[4]-x2
  a7=t[7]-x0-x1-x2
  a8=t[8]-x3
  a11=t[11]-x0-x1-x3
  a13=t[13]-x0-x2-x3
  a14=t[14]-x1-x2-x3
  m0=max(a2,a4,a8,a14)-max(a1+x0,a7+x0,a11+x0,a13+x0)
  m1=max(a1,a4,a8,a13)-max(a2+x1,a7+x1,a11+x1,a14+x1)
  m2=max(a1,a2,a8,a11)-max(a4+x2,a7+x2,a13+x2,a14+x2)
  m3=max(a1,a2,a4,a7)-max(a8+x3,a11+x3,a13+x3,a14+x3)
  return m0,m1,m2,m3

@njit(cache=True)
def fast_quotient(s,blocks,inside,cp,eq,vp,ve,single,tab,group,moves,iters,mode,p):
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
   v0,v1,v2,v3=blocks[b]
   o0,o1,o2,o3=maxlog_block(tab[b],s[inside[b]],agg[v0],agg[v1],agg[v2],agg[v3])
   out[v0]=o0;out[v1]=o1;out[v2]=o2;out[v3]=o3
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


class FastQuotient(Quotient):
 def one(self,s,tab,group,mode):
  if mode!=0:return super().one(s,tab,group,mode)
  h,cost,_=fast_quotient(s,*self.args,tab,group,self.moves,self.iters,mode,self.p)
  res=(self.c.syndrome(h)^s)[self.keep]
  h=repair(h,cost,self.ends,self.moves,res,len(self.keep))
  assert np.array_equal(self.c.syndrome(h),s)
  return h
