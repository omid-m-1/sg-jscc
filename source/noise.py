"""Unchanged physical fault bank and convolution from supplied older package."""
import numpy as np
W=4
checks=[(i*W+j,i*W+j+1,(i+1)*W+j,(i+1)*W+j+1) for i in range(W-1) for j in range(W-1) if (i+j)%2==0]
plaquettes=[(i*W+j,i*W+j+1,(i+1)*W+j,(i+1)*W+j+1) for i in (0,2) for j in (0,2)]
def banks_for(family):
 b=[]
 if W==2:
  # Single complete X plaquette: two disjoint pair orientations, then
  # one-pair controls with different coverage. Same p on all qubits.
  return [((0,2),(1,3)), ((0,1),(2,3)), ((0,2),), ((0,1),)]
 for k in range(4):
  pairs=[]
  for j,(a,c,d,e) in enumerate(plaquettes):
   if family=='full': active=(k<2 or j%2==k%2)
   elif family=='sparse': active=(j<3 if k<2 else j%2==k%2)
   elif family=='mixed': active=(k<2 or j//2==k%2)
   else: raise ValueError(family)
   if not active:continue
   vertical=(k==0 or k==2) ^ (family=='mixed' and j%2==1)
   pairs.extend([(a,d),(c,e)] if vertical else [(a,c),(d,e)])
  b.append(tuple(pairs))
 return b

def laws(p,r,family):
 banks=banks_for(family);pairs=sorted(set(sum((list(b) for b in banks),[])))
 H=np.zeros((len(checks),W*W),np.uint8)
 for i,z in enumerate(checks): H[i,list(z)]=1
 F=np.concatenate([H,np.stack([H[:,i]^H[:,j] for i,j in pairs],axis=1)],axis=1)
 mask=(F*(1<<np.arange(len(checks)))[:,None]).sum(0);ns=1<<len(checks);ix=np.arange(ns)
 rates=np.full((4,F.shape[1]),0.);rates[:,:W*W]=p
 for k,b in enumerate(banks):
  for i,j in b:
   rates[k,[i,j]]=(p-r)/(1-2*r);rates[k,W*W+pairs.index((i,j))]=r
 def conv(rr,skip=-1):
  a=np.zeros(ns);a[0]=1
  for j,t in enumerate(rr):
   if j!=skip:a=(1-t)*a+t*a[ix^mask[j]]
  return a
 prob=np.stack([conv(rr) for rr in rates]); joint=np.stack([np.stack([t*conv(rr,j)[ix^mask[j]] for j,t in enumerate(rr)],axis=-1) for rr in rates])
 return pairs,rates,prob,joint,H

