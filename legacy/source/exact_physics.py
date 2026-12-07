"""Distance-generic exact joint P_k(syndrome, logical Z) for rotated CSS pure-Z faults.

Exponential in # X stabilizers: safe at d3 and d5, deliberately refuses
larger d. Independent single-qubit Z and disjoint correlated ZZ Bernoulli
mechanisms are convolved over the syndrome+logical vector. No training labels,
hand-picked answers or simulation outcomes used.
"""
import numpy as np
from surface import SurfaceCode
from surface_run import SurfaceNoise,PI0,TEST

def exact_joint(noise,max_states=1<<17):
 code=noise.code;M=code.m
 nstate=1<<(M+1)
 if nstate>max_states:raise MemoryError('Exact syndrome table exponential; use graph/learned source experts for larger distances')
 fault_m=np.zeros(code.n,dtype=np.int64)
 for q,c in enumerate(code.column_checks):
  fault_m[q]=sum(1<<int(a) for a in c)
 logmap=np.zeros(code.n,np.int64);logmap[code.logical_x]=1
 fault_m|=logmap<<M
 idx=np.arange(nstate,dtype=np.int64)
 P=np.empty((4,nstate),np.float64)
 for k in range(4):
  p=np.zeros(nstate,dtype=np.float64);p[0]=1
  for q in range(code.n):
   prob=noise.singles[k][q]
   p=(1-prob)*p+prob*p[idx^fault_m[q]]
  for u,v in noise.banks[k]:
   prob=noise.r
   p=(1-prob)*p+prob*p[idx^(fault_m[u]^fault_m[v])]
  P[k]=p
 out=P.reshape(4,2,1<<M).transpose(0,2,1)
 assert np.allclose(out.sum(axis=(1,2)),1.,atol=1e-11)
 return out

def metrics(noise):
 tab=exact_joint(noise)
 src=np.einsum('k,ksl->sl',PI0,tab)
 dst=np.einsum('k,ksl->sl',TEST,tab)
 ds=src[:,1]>src[:,0]
 dt=dst[:,1]>dst[:,0]
 target_bayes=np.min(dst,axis=1).sum()
 src_on_target=dst[np.arange(len(ds)),1-ds].sum()
 rank=int(np.linalg.matrix_rank(np.vstack([noise.U,np.ones((1,4))])))
 return dict(d=noise.code.d,p=noise.p,r=noise.r,density=len(noise.banks[0])/noise.code.n,
             hash=noise.digest,swap_primary=int(noise.banks[0][0] != sorted(noise.banks)[0][0]) if False else None,
             target_bayes=float(target_bayes),source_bayes_on_target=float(src_on_target),
             decision_headroom_pp=float(100*(src_on_target-target_bayes)),
             source_bayes_on_source=float(np.min(src,axis=1).sum()),
             source_vs_target_decision_diff=float(np.mean(ds!=dt)),
             first_order_augmented_rank=rank,
             max_rare_common_first_order_response_diff=float(np.max(abs(noise.U[:,0]-noise.U[:,1]))))

if __name__=='__main__':
 for d in [3,5]:
  for p,r in [(.08,.07),(.14,.13),(.16,.15),(.20,.19)]:
   c=SurfaceCode(d)
   for sw in [False,True]:
    n=SurfaceNoise(c,p,r,swap_primary=sw)
    print(d,sw,metrics(n))
