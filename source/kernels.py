"""Unchanged BP and forest routines extracted from supplied older package."""
import numpy as np
from numba import njit
@njit(cache=True)
def bp_llr(n,m,edge_check,edge_var,check_ptr,check_edge,var_ptr,var_edge,syn,llr0,iters,damp):
 E=len(edge_check)
 q=np.empty(E,np.float64);rr=np.zeros(E,np.float64)
 for e in range(E):q[e]=llr0[edge_var[e]]
 post=np.empty(n,np.float64)
 hard=np.zeros(n,np.uint8)
 for step in range(iters):
  newrr=np.zeros(E,np.float64)
  for a in range(m):
   start=check_ptr[a];end=check_ptr[a+1]
   for j in range(start,end):
    ei=check_edge[j]
    sign=-1.0 if syn[a] else 1.0
    mn=1e8
    for kk in range(start,end):
     ej=check_edge[kk]
     if ej==ei:continue
     z=q[ej]
     if z<0:sign=-sign
     if abs(z)<mn:mn=abs(z)
    newrr[ei]=sign*mn*.78
  for e in range(E):rr[e]=damp*rr[e]+(1-damp)*newrr[e]
  for i in range(n):
   z=llr0[i]
   for j in range(var_ptr[i],var_ptr[i+1]):z+=rr[var_edge[j]]
   post[i]=z
   hard[i]=1 if z<0 else 0
  ok=True
  for a in range(m):
   parity=0
   for j in range(check_ptr[a],check_ptr[a+1]):parity^=hard[edge_var[check_edge[j]]]
   if parity != syn[a]:ok=False;break
  if ok:return hard,post,True,step+1
  for e in range(E):q[e]=post[edge_var[e]]-rr[e]
 return hard,post,False,iters

@njit(cache=True)
def root(p,x):
 while p[x]!=x:
  p[x]=p[p[x]]; x=p[x]
 return x

@njit(cache=True)
def forest_osd(hard,post,syn,ends,m):
 # Greedy minimum-reliability independent graph incidence columns: spanning tree.
 # The virtual boundary has no parity constraint. Zero columns are ignored.
 parent=np.arange(m+1); selected=np.empty(m,np.int64); count=0
 for e in np.argsort(np.abs(post)):
  a,b=ends[e]; u=root(parent,a);v=root(parent,b)
  if u!=v:
   parent[u]=v;selected[count]=e;count+=1
   if count==m:break
 if count!=m:raise ValueError('rank deficient graph')
 adj=np.full((m+1,),-1,np.int64); nxt=np.empty(2*m,np.int64);edge=np.empty(2*m,np.int64);other=np.empty(2*m,np.int64)
 residual=np.zeros(m+1,np.uint8);residual[:m]=syn
 for j in range(len(hard)):
  a,b=ends[j]
  if hard[j]:residual[a]^=1;residual[b]^=1
 for j in range(m):
  e=selected[j];a,b=ends[e]
  nxt[2*j]=adj[a];adj[a]=2*j;edge[2*j]=e;other[2*j]=b
  nxt[2*j+1]=adj[b];adj[b]=2*j+1;edge[2*j+1]=e;other[2*j+1]=a
 order=np.empty(m+1,np.int64);order[0]=m;par=np.full(m+1,-1,np.int64);pe=np.full(m+1,-1,np.int64);par[m]=m
 n=1;i=0
 while i<n:
  a=order[i];j=adj[a]
  while j>=0:
   b=other[j]
   if par[b]<0:
    par[b]=a;pe[b]=edge[j];order[n]=b;n+=1
   j=nxt[j]
  i+=1
 if n!=m+1:raise ValueError('disconnected graph')
 out=hard.copy()
 for i in range(m,0,-1):
  a=order[i]
  if residual[a]:out[pe[a]]^=1;residual[par[a]]^=1
 return out

