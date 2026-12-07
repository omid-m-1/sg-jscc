"""Latent-reset joint-state contraction and exact patch evidence.
One horizontal tile chain per four-row band. Regime transitions T=rho I+(1-rho)pi.
All inference is conditional on source-model probabilities, never target labels.
"""
import numpy as np
from numba import njit
from scipy.special import logsumexp
from local_latent import project,xor_transform,TileOrbit

@njit(cache=True)
def evidence_forward(em,rows,pi,rho,post):
    # pair emissions indexed by k_left,k_right; single last tile has diagonal emission
    R,W=rows.shape;K=len(pi);ll=0.;T=rho*np.eye(K)+(1-rho)*pi
    for r in range(R):
        alpha=np.empty((W+1,K));alpha[0]=pi
        for j in range(W):
            E=em[rows[r,j]];a=alpha[j];v=np.zeros(K)
            for k in range(K):
                for h in range(K):v[h]+=a[k]*E[k,h]*(T[k,h] if not (j==W-1 and rows[r,j]>=len(em)//2) else (1. if k==h else 0.))
            z=v.sum();ll+=np.log(max(z,1e-300));v/=max(z,1e-300)
            alpha[j+1]=v@T
        if post.size:
            beta=np.ones(K)
            for j in range(W-1,-1,-1):
                E=em[rows[r,j]];single=(j==W-1 and rows[r,j]>=len(em)//2);b=T@beta if j<W-1 else beta
                joint=np.zeros((K,K));back=np.zeros(K)
                for k in range(K):
                    for h in range(K):
                        x=E[k,h]*(T[k,h] if not single else (1. if k==h else 0.))*b[h];back[k]+=x;joint[k,h]=alpha[j,k]*x
                z=joint.sum();post[r,2*j]=joint.sum(1)/max(z,1e-300)
                if not single:post[r,2*j+1]=joint.sum(0)/max(z,1e-300)
                beta=back/max(back.sum(),1e-300)
    return ll

@njit(cache=True)
def evidence_all(em,rows,priors,rhos):
    out=np.empty((len(priors),len(rhos)));K=em.shape[1]
    for i in range(len(priors)):
        pi=priors[i]
        for j in range(len(rhos)):
            rho=rhos[j];T=(1-rho)*pi+rho*np.eye(K);ll=0.;a=np.empty(K);v=np.empty(K)
            for row in rows:
                a[:]=pi
                for ix in row:
                    E=em[ix];single=ix>=len(em)//2;z=0.
                    for h in range(K):
                        val=0.
                        if single:val=a[h]*E[h,h]
                        else:
                            for k in range(K):val+=a[k]*E[k,h]*T[k,h]
                        v[h]=val;z+=val
                    ll+=np.log(max(z,1e-300))
                    for h in range(K):a[h]=rho*v[h]/max(z,1e-300)+(1-rho)*pi[h]
            out[i,j]=ll
    return out

class PatchChain:
    def __init__(self,c,tiles,P):
        self.nt=(c.d-1)//4;self.K=len(P);self.c=c
        if c.d==3:self.nt=0;return
        d=c.d;lookup={tuple(sorted(z)):i for i,z in enumerate(c.xchecks)};nt=self.nt;ci=[];single=[]
        # horizontal disjoint two-tile patches; one singleton at right if needed
        def support(w):return [[(a,b),(a,b+1),(a+1,b),(a+1,b+1)] for a in range(3) for b in range(w-1) if (a+b)%2==0]
        z=support(8);masks=[[sum(1<<(4*a+b%4) for a,b in zz if b//4==t) for zz in z] for t in (0,1)]
        A,_=project(P,masks[0]);B,_=project(P,masks[1]);N=A.shape[1];v=xor_transform(xor_transform(A)[:,None,:]*xor_transform(B)[None,:,:])/N
        v=np.maximum(v,1e-300);v/=v.sum(2,keepdims=True);self.N=N;self.em=np.ones((2*N,self.K,self.K));self.em[:N]=v.transpose(2,0,1)
        z0=support(4);p0,_=project(P,[sum(1<<(4*a+b) for a,b in zz) for zz in z0]);self.em[N:N+p0.shape[1]]=np.broadcast_to(p0.T[:,:,None],(p0.shape[1],self.K,self.K))
        for i in range(nt):
            for j in range(0,nt,2):
                w=8 if j+1<nt else 4;zz=z if w==8 else z0
                ids=[lookup[tuple(sorted((4*i+a)*d+4*j+b for a,b in q))] for q in zz]
                (ci if w==8 else single).append(ids)
        self.ci=np.array(ci,int).reshape(-1,len(z));self.single=np.array(single,int).reshape(-1,len(z0));self.mask=1<<np.arange(len(z));self.mask0=1<<np.arange(len(z0))
    def indices(self,s):
        nt=self.nt
        if not nt:return np.empty((0,0),int)
        rows=np.empty((nt,(nt+1)//2),int)
        rows[:,:nt//2]=(s[self.ci]@self.mask).reshape(nt,nt//2)
        if nt%2:rows[:,-1]=self.N+s[self.single]@self.mask0
        return rows
    def evaluate(self,s,priors,rhos):
        rows=self.indices(s)
        if not self.nt:return np.zeros((len(priors),len(rhos))),np.zeros(self.K),rows
        ll=evidence_all(self.em,rows,priors,rhos);g=np.log(self.em[rows.ravel()][:,np.arange(self.K),np.arange(self.K)]).sum(0)
        return ll,g,rows
    def posterior(self,rows,pi,rho):
        if not self.nt:return pi[None,:]
        post=np.empty((self.nt,self.nt,self.K));evidence_forward(self.em,rows,pi,rho,post);return post.reshape(-1,self.K)

@njit(cache=True)
def chain_contract(pat,prob,types,bandptr,left,right,logical,nl,nr,nbits,pi,rho):
    # Internal pure-regime tile stabilizers already summed in prob.
    K=len(pi);a=0.;b=-np.inf
    for band in range(len(bandptr)-1):
        lo=bandptr[band];hi=bandptr[band+1];mass=np.full(2,-np.inf)
        for mask in range(1<<nbits[band]):
            v=np.zeros((K,4));v[:,0]=pi;z=0.
            for f in range(lo,hi):
                nxt=np.zeros((K,4));base=pat[f]^logical[f,mask]
                for k in range(K):
                    tab=prob[k,types[f]]
                    for x in range(nl[f]):
                        for y in range(nr[f]):nxt[k,y]+=v[k,x]*tab[base^left[f,x]^right[f,y]]
                scale=nxt.sum()
                if scale<=0.:z=-np.inf;break
                z+=np.log(scale);nxt/=scale
                for y in range(nr[f]):
                    sm=nxt[:,y].sum()
                    for k in range(K):v[k,y]=rho*nxt[k,y]+(1-rho)*pi[k]*sm
            l=(mask&1)^((mask>>1)&1);mass[l]=np.logaddexp(mass[l],z)
        aa=np.logaddexp(a+mass[0],b+mass[1]);bb=np.logaddexp(a+mass[1],b+mass[0]);a=aa;b=bb
    return np.array([a,b])

@njit(cache=True)
def chain_union(pats,labels,prob,args,pi,rho):
    out=np.full(2,-np.inf)
    for j in range(len(pats)):
        z=chain_contract(pats[j],prob,*args,pi,rho);l=labels[j]
        out[0]=np.logaddexp(out[0],z[l]);out[1]=np.logaddexp(out[1],z[l^1])
    return out

class CoherenceOrbit:
    def __init__(self,orb):self.orb=orb
    def score(self,cc,pi,rho):
        o=self.orb;xs=np.stack(list({o.uc.key(x):x for x in cc}.values()));pats=np.pad(xs,((0,0),(0,1)))[:,o.indices]@o.mask;labels=o.c.logical_label(xs).astype(np.int64)
        return chain_union(pats,labels,o.bank,o.args,pi,rho)
