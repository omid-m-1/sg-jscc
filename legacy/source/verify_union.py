import numpy as np,itertools
from scipy.special import logsumexp
from surface import SurfaceCode
from stripe_joint import Stripe,conditional_mass
from union_coset import UnionCoset
from disagreement import fit
c=SurfaceCode(3);_,_,M,_,_=fit(.1,.095,1);b=np.array([[0,1,3,4]]);g=np.log(M[:,[0]]);s=Stripe(c,b,.1,M.mean(0)[[0]]);uc=UnionCoset(s,g)
H=[]
for z in c.zchecks:
 if min(z)//c.d%2==0:
  x=np.zeros(c.n,np.uint8);x[list(z)]=1;H.append(x)
for r in range(0,c.d,2):
 x=np.zeros(c.n,np.uint8);x[r*c.d:(r+1)*c.d]=1;H.append(x)
h=np.random.default_rng(42).integers(0,2,c.n,dtype=np.uint8);mass=[[],[]]
for a in itertools.product((0,1),repeat=len(H)):
 x=h.copy()
 for i,t in enumerate(a):
  if t:x^=H[i]
 assert uc.key(x)==uc.key(h);assert np.array_equal(c.syndrome(x),c.syndrome(h));p=uc.pattern(x);mass[int(c.logical_label(x))^int(c.logical_label(h))].append(np.sum(s.lp[np.arange(s.N),p]))
p=uc.pattern(h);exact=conditional_mass(p,s.lp,*s.args,*s.last);np.testing.assert_allclose(exact,[logsumexp(x) for x in mass],atol=1e-11)
print('Brute force subgroup check PASS',exact,'states',sum(map(len,mass)))
