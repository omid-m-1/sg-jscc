"""Local latent mixture contraction on the exact legacy JSCC orbit support.
The hidden regime is redrawn independently per 4x4 tile. Exact within that
physical model and the restricted orbit union, not full-code ML.
"""
import numpy as np
from numba import njit
from scipy.special import logsumexp

BITS=((np.arange(65536,dtype=np.int64)[:,None]>>np.arange(16))&1).astype(np.uint8)
IX=np.arange(65536,dtype=np.int64)

def physical_tile(p,r,family='sparse'):
    from noise import laws,plaquettes
    pairs,rates,*_=laws(p,r,family);P=np.zeros((4,65536));P[:,0]=1.
    for j in range(rates.shape[1]):
        mask=(1<<j) if j<16 else (1<<pairs[j-16][0])^(1<<pairs[j-16][1]);t=rates[:,j,None];P=(1-t)*P+t*P[:,IX^mask]
    assert np.allclose(P.sum(1),1.)
    return P

def xor_transform(v):
    a=v.copy();n=a.shape[-1];h=1
    while h<n:
        b=a.reshape(-1,n//(2*h),2,h);x=b[:,:,0].copy();y=b[:,:,1].copy();b[:,:,0]=x+y;b[:,:,1]=x-y;h*=2
    return a

def project(P,masks):
    N=1<<len(masks);m=np.zeros(65536,np.int64)
    for j,mask in enumerate(masks):
        bits=np.flatnonzero((mask>>np.arange(16))&1);m|=(BITS[:,bits].sum(1).astype(np.int64)%2)<<j
    return np.stack([np.bincount(m,weights=x,minlength=N) for x in P]),m

class Evidence:
    """Disjoint horizontal two-tile patches; exact independent-patch likelihood."""
    def __init__(self,c,tiles,bank):
        from noise import checks
        self.K=len(bank);self.groups=[];self.local=None;self.L=None;self.probs=None
        if c.d==3:return
        d=c.d;nt=(d-1)//4;lookup={tuple(sorted(z)):i for i,z in enumerate(c.xchecks)}
        self.local=np.array([[lookup[tuple(sorted(t[list(z)]))] for z in checks] for t in tiles]);self.L,self.idx=project(bank,[sum(1<<i for i in z) for z in checks]);self.probs=self.L
        # use each tile exactly once; internal patch X checks only, omit outer boundary checks
        for width in (8,4):
            starts=[(i,j) for i in range(nt) for j in range(0,nt,2) if (8 if j+1<nt else 4)==width]
            if not starts:continue
            support=[[(a,b),(a,b+1),(a+1,b),(a+1,b+1)] for a in range(3) for b in range(width-1) if (a+b)%2==0]
            masks=[]
            for tile in range(width//4):masks.append([sum(1<<(4*a+b%4) for a,b in z if b//4==tile) for z in support])
            m0,_=project(bank,masks[0]);v=m0
            if width==8:
                m1,_=project(bank,masks[1]);v=xor_transform(xor_transform(m0)*xor_transform(m1))/m0.shape[1]
            v=np.maximum(v,1e-300);v/=v.sum(1,keepdims=True)
            ci=np.array([[lookup[tuple(sorted((4*i+a)*d+4*j+b for a,b in z))] for z in support] for i,j in starts]);self.groups.append((np.log(v),ci,1<<np.arange(len(support))))
    def evidence(self,s):
        out=np.zeros(self.K)
        for lp,ci,mask in self.groups:out+=lp@np.bincount(s[ci]@mask,minlength=lp.shape[1])
        return out
    def indices(self,s):return s[self.local]@(1<<np.arange(self.local.shape[1])) if self.local is not None else np.zeros(1,int)

@njit(cache=True)
def contract_one(pat,prob,types,bandptr,left,right,logical,nl,nr,nbits):
    a=0.;b=-np.inf
    for band in range(len(bandptr)-1):
        lo=bandptr[band];hi=bandptr[band+1];mass=np.full(2,-np.inf)
        for mask in range(1<<nbits[band]):
            v=np.zeros(4);v[0]=1.;z=0.
            for f in range(lo,hi):
                nxt=np.zeros(4);base=pat[f]^logical[f,mask];tab=prob[types[f]]
                for x in range(nl[f]):
                    for y in range(nr[f]):nxt[y]+=v[x]*tab[base^left[f,x]^right[f,y]]
                scale=nxt.sum()
                if scale<=0.:z=-np.inf;break
                z+=np.log(scale);v=nxt/scale
            l=(mask&1)^((mask>>1)&1);mass[l]=np.logaddexp(mass[l],z)
        aa=np.logaddexp(a+mass[0],b+mass[1]);bb=np.logaddexp(a+mass[1],b+mass[0]);a=aa;b=bb
    return np.array([a,b])

@njit(cache=True)
def all_scores(pats,labels,bank,args):
    out=np.full((len(bank),2),-np.inf)
    for j in range(len(pats)):
        for k in range(len(bank)):
            z=contract_one(pats[j],bank[k],*args);l=labels[j]
            out[k,0]=np.logaddexp(out[k,0],z[l]);out[k,1]=np.logaddexp(out[k,1],z[l^1])
    return out

class TileOrbit:
    """Same generators as JSCC, arranged into 4-row transfer chains.
    Sum internal Z generators once into each local table; boundary variables
    consist of at most two shared Z generators, so transfer width <=4 states.
    Each band enumerates two independent logical row toggles.
    """
    def __init__(self,c,uc,p,bank,blockbank):
        d=c.d;self.c=c;self.uc=uc;K=len(bank);chunks=[];bandptr=[0];nbits=[]
        # d3 source only has the first 2x2 block; use a single 3x3 chunk.
        for r in range(0,d,4):
            h=min(4,d-r);nbits.append((h+1)//2)
            for col in range(0,d,4):
                w=min(4,d-col);chunks.append([(r+a)*d+col+b for a in range(h) for b in range(w)])
            bandptr.append(len(chunks))
        fac=np.empty(c.n,int);bit=np.empty(c.n,int)
        for f,qs in enumerate(chunks):fac[qs]=f;bit[qs]=1<<np.arange(len(qs))
        internal=[[] for _ in chunks];lm=[np.zeros(4,np.int64) for _ in chunks];L=[[] for _ in chunks];R=[[] for _ in chunks]
        for z in c.zchecks:
            r=min(z)//d
            if r%2:continue
            masks={}
            for q in z:masks[fac[q]]=masks.get(fac[q],0)^bit[q]
            fs=sorted(masks)
            if len(fs)==1:internal[fs[0]].append(masks[fs[0]])
            else:
                assert len(fs)==2 and fs[1]==fs[0]+1
                R[fs[0]].append(masks[fs[0]]);L[fs[1]].append(masks[fs[1]])
        for f,qs in enumerate(chunks):
            top=min(qs)//d;rs=(top,top+2)
            for mask in range(4):
                lm[f][mask]=sum(bit[q] for q in qs if any((mask>>j)&1 and q//d==r for j,r in enumerate(rs)))
        def masks(v):
            assert len(v)<=2
            return [0 if k==0 else int(np.bitwise_xor.reduce([x for i,x in enumerate(v) if k>>i&1])) for k in range(1<<len(v))]
        left=np.zeros((len(chunks),4),int);right=left.copy();nl=[];nr=[];types=[];tables=[];tables0=[];seen={};indices=np.full((len(chunks),16),c.n,int)
        for f,qs in enumerate(chunks):
            indices[f,:len(qs)]=qs;ll=masks(L[f]);rr=masks(R[f]);left[f,:len(ll)]=ll;right[f,:len(rr)]=rr;nl.append(len(ll));nr.append(len(rr));N=len(qs);key=(N,tuple(internal[f]),d==3)
            if key not in seen:
                seen[key]=len(tables);ix=np.arange(1<<N,dtype=np.int64)
                if N==16 and d!=3:
                    v=bank.copy();v0=blockbank.copy()
                elif d==3:
                    # Marginalize physical tile to top-left 2x2; independent other 5 qubits.
                    smallmap=BITS[:,[0,1,4,5]]@(1<<np.arange(4));q=np.stack([np.bincount(smallmap,weights=x,minlength=16) for x in bank]);q0=np.stack([np.bincount(smallmap,weights=x,minlength=16) for x in blockbank]);sel=((ix>>0)&1)|(((ix>>1)&1)<<1)|(((ix>>3)&1)<<2)|(((ix>>4)&1)<<3);cnt=((ix[:,None]>>np.array([2,5,6,7,8]))&1).sum(1);wgt=p**cnt*(1-p)**(5-cnt);v=q[:,sel]*wgt;v0=q0[:,sel]*wgt
                else:
                    cnt=((ix[:,None]>>np.arange(N))&1).sum(1);v=np.broadcast_to(p**cnt*(1-p)**(N-cnt),(K,len(ix))).copy();v0=v.copy()
                for m in internal[f]:v=v+v[:,ix^m];v0=v0+v0[:,ix^m]
                pad=np.zeros((K,65536));pad[:,:len(ix)]=v;tables.append(pad);pad=np.zeros((K,65536));pad[:,:len(ix)]=v0;tables0.append(pad)
            types.append(seen[key])
        self.indices=indices;self.bank=np.stack(tables,axis=1);self.blockbank=np.stack(tables0,axis=1);self.args=(np.array(types),np.array(bandptr),left,right,np.stack(lm),np.array(nl),np.array(nr),np.array(nbits));self.mask=1<<np.arange(16)
    def score(self,candidates,which='joint',ids=None):
        uniq={}
        for x in candidates:uniq.setdefault(self.uc.key(x),x)
        xs=np.stack(list(uniq.values()));pats=np.pad(xs,((0,0),(0,1)))[:,self.indices]@self.mask;labels=self.c.logical_label(xs).astype(np.int64);bank=self.bank if which=='joint' else self.blockbank
        return all_scores(pats,labels,bank if ids is None else bank[ids],self.args)

def product_bank(M,priors):
    from noise import plaquettes
    pat=np.stack([BITS[:,list(b)]@(1<<np.arange(4)) for b in plaquettes],axis=1);p=np.einsum('qk,kba->qba',priors,M);out=np.ones((len(priors),65536))
    for b in range(4):out*=p[:,b,pat[:,b]]
    return out

def proposal_bank(P,priors):
    from noise import checks,plaquettes
    bank=priors@P;obs,idx=project(bank,[sum(1<<i for i in z) for z in checks]);tab=np.zeros((len(bank),obs.shape[1],4,16))
    for k in range(len(bank)):
        for b,qs in enumerate(plaquettes):
            j=BITS[:,list(qs)]@(1<<np.arange(4));tab[k,:,b,:]=np.bincount(idx*16+j,weights=bank[k],minlength=obs.shape[1]*16).reshape(-1,16)/np.maximum(obs[k,:,None],1e-300)
    return np.log(np.maximum(tab,1e-15))
