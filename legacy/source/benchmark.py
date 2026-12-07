"""Unified fresh/replay physical benchmark. No stored predictions are used to decode.
Python wall and process CPU timings exclude setup, simulation and JIT warmup.
A shared candidate stage is charged in full to each candidate-based method.
"""
import argparse,csv,json,os,sys,time,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.special import logsumexp
from surface import SurfaceCode
from local import laws,plaquettes,W
from disagreement import fit
from quotient import Quotient
from stripe_joint import Stripe,approximate_normalized
from interaction_repair import InteractionRepair
from union_coset import UnionCoset,allmass
from residual_ascent import score,optimize
from nested_strips import NestedStrips
from regime_bounds import RegimeBounds
from union_coset import correction_for_label
from scalable import FastBP
from joint_local import JointDecoder
from baselines import SumBP,FaultMatching
from adaptive import source_components
from candidate import Q

class SparseMWPM:
    def __init__(self,c,p):
        import pymatching
        self.c=c;self.m=pymatching.Matching();w=float(np.log((1-p)/p));seen=set()
        for q,ck in enumerate(c.column_checks):
            ends=tuple(sorted(map(int,ck)))
            if ends in seen:continue # equal cost parallel edges: deterministic first representative
            seen.add(ends)
            if len(ends)==1:self.m.add_boundary_edge(ends[0],fault_ids=q,weight=w)
            elif len(ends)==2:self.m.add_edge(*ends,fault_ids=q,weight=w)
            else:raise ValueError('not graphlike')
        assert self.m.num_detectors==c.m
    def decode(self,s):
        z=self.m.decode(s);x=np.zeros(self.c.n,np.uint8);x[:len(z)]=z;return x

def label(c,x,s):
    assert np.array_equal(c.syndrome(x),s),'invalid recovery'
    return int(c.logical_label(x))

def jscc(uc,cand):
    uniq={}
    for x in cand:uniq.setdefault(uc.key(x),x)
    xs=list(uniq.values());pats=np.stack([uc.pattern(x) for x in xs]);labels=np.array([int(uc.c.logical_label(x)) for x in xs]);m=allmass(pats,labels,uc.tables[1:],uc.st.args,uc.st.last);v=logsumexp(m,axis=(0,1));return int(v[1]>v[0]),v

def jra(uc,cand,s,sweeps=3):
    c=uc.c;st=uc.st;group=uc.tables[1:];pts=list(cand);labels=[int(c.logical_label(x)) for x in pts]
    if len(set(labels))<2:
        for x in cand:
            y=x.copy();y[c.logical_z]^=1;pts.append(y);labels.append(labels[0]^1)
    pats=np.stack([uc.pattern(x) for x in pts]);labels=np.array(labels);v=[]
    for l in range(2):
        ids=np.flatnonzero(labels==l);j=max(ids,key=lambda i:score(pats[i],group)[0]);pat,sc,_=optimize(pats[j].copy(),group,st.args,st.last,sweeps,True);x=((pat[st.fac]&st.bit)!=0).astype(np.uint8);assert label(c,x,s)==l;v.append(sc)
    return int(v[1]>v[0])

def run(a):
    d,seed,n,p,r,rt=a.d,a.seed,a.n,a.p,a.r,a.rt;assert 0<p<.5 and 0<=r<p and 0<=rt<p and n>0;family=a.target_family;out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    t0=time.perf_counter();c=SurfaceCode(d);_,_,M,models,_=fit(p,r,seed,8);pairs,rates,*_=laws(p,rt,family);small=d==3
    tiles=np.array([[0,1,3,4]]) if small else np.array([[(i+aa)*d+j+b for aa in range(W) for b in range(W)] for i in range(0,d-W+1,W) for j in range(0,d-W+1,W)])
    blocks=tiles.copy() if small else tiles[:,np.array(plaquettes)].reshape(-1,4);types=np.array([0]) if small else np.tile(np.arange(4),len(tiles));tab=M.mean(0)[types];group=np.log(np.maximum(M[:,types],1e-15));lp=np.log(tab)
    quo=Quotient(c,blocks,p,a.iters);st=Stripe(c,blocks,p,tab);ir=InteractionRepair(quo,tab,group);uc=UnionCoset(st,group);nest=NestedStrips(uc,a.width);rb=RegimeBounds(uc);wider=NestedStrips(uc,a.wider) if a.wider else None
    # All methods receive identical physical syndromes. MWPM dependency is mandatory by default.
    mw=None;mw_backend='disabled'
    if a.mwpm!='off':
        try:mw=SparseMWPM(c,p);mw_backend='PyMatching sparse blossom'
        except ImportError:
            if a.mwpm=='required':raise RuntimeError('Install pymatching (see README). No MWPM approximation substituted.')
            if d<=19:
                from mwpm_control import MWPM
                mw=MWPM(c);mw_backend='NetworkX exact uniform MWPM'
            else:mw_backend='unavailable'
    fixed={k:v[types] for k,v in models.items() if k in ['Fixed ERM','Fixed balanced','Fixed KL-DRO','Fixed SR-DRO','Fixed SR-DRO+excess','Fixed reach-KL+excess']}
    bp=FastBP(c,np.full(c.n,p),a.iters);sb=SumBP(c,np.full(c.n,p),a.iters);dec=JointDecoder(c,blocks,p,a.iters,0)
    extra={}
    if a.fault_baselines and (mw_backend.startswith('PyMatching') or d<=19):
        _,_,_,ap,ar,si=source_components(c,p,r);fault=FaultMatching(c,ap,ar,si,a.iters);extra={'Fault-aware MWPM':lambda s:fault.decode(s),'Fault-aware belief matching':lambda s:fault.decode(s,True)}
    if a.official_ldpc:
        from scipy.sparse import csr_matrix
        from ldpc import BpOsdDecoder
        H=csr_matrix((np.ones(sum(map(len,c.column_checks)),np.uint8),(np.concatenate(c.column_checks),np.repeat(np.arange(c.n),[len(x) for x in c.column_checks]))),shape=(c.m,c.n));osd=BpOsdDecoder(H,error_rate=p,bp_method='product_sum',max_iter=a.iters,schedule='parallel',osd_method='osd_0',osd_order=0);extra['Official LDPC BP+OSD0']=lambda s:np.asarray(osd.decode(s),np.uint8)
    setup=time.perf_counter()-t0
    rng=np.random.default_rng(seed+91287000);original_n=a.original_n or n
    def draw(k,rng):
        rr=rates[np.full(len(tiles),k)];h=(rng.random(rr.shape)<rr).astype(np.uint8);e=(rng.random(c.n)<p).astype(np.uint8);loc=h[:,:16].copy()
        for j,(u,v) in enumerate(pairs):loc[:,u]^=h[:,16+j];loc[:,v]^=h[:,16+j]
        e[tiles]=loc[:,[0,1,4,5]] if small else loc;return e,c.syndrome(e)
    def timed(fn):
        c0=time.process_time_ns();w0=time.perf_counter_ns();res=fn();return res,(time.perf_counter_ns()-w0)/1e6,(time.process_time_ns()-c0)/1e6
    def one(s,y,i,k):
        fail={};wall={};cpu={}
        def rec(name,fn,shared=(0.,0.),physical=True):
            x,w,t=timed(fn);l=label(c,x,s) if physical else int(x);fail[name]=l^y;wall[name]=w+shared[0];cpu[name]=t+shared[1]
        if mw:rec('MWPM',lambda:mw.decode(s))
        rec('BP+OSD0',lambda:bp.decode(s));rec('Sum-product BP+OSD0',lambda:sb.decode(s))
        for name,fn in extra.items():rec(name,lambda:fn(s))
        for name,v in fixed.items():rec(name,lambda:dec.one(s,v))
        x,w0,t0=timed(lambda:quo.one(s,lp,group,0));fail['PLCD']=label(c,x,s)^y;wall['PLCD']=w0;cpu['PLCD']=t0
        def candidates():
            _,raw=ir.decode(s,seed*100000+k*original_n+i,True);return np.concatenate([raw,np.stack([quo.one(s,group[j],group,0) for j in range(4)])])
        cand,w1,t1=timed(candidates);shared=(w0+w1,t0+t1)
        # The inherited JSCC uses anchor for additive controls only; its joint scorer does not require it.
        # Charge anchor anyway: exact original candidate pipeline, fair for all variants.
        (l2,v2),w2,t2=timed(lambda:jscc(uc,cand));fail['JSCC']=l2^y;wall['JSCC']=w2+shared[0];cpu['JSCC']=t2+shared[1]
        rec('JRA',lambda:jra(uc,cand,s,a.sweeps),shared,False)
        (l4,v4,_),w4,t4=timed(lambda:nest.evaluate(cand));name=f'Nested-{a.width}';fail[name]=l4^y;wall[name]=w4+shared[0];cpu[name]=t4+shared[1]
        # Nested evidence must dominate the smaller union in each logical class.
        assert np.all(v4>=v2-1e-6),(d,v2,v4)
        # Fixed margin threshold; gate runs smaller width first, then widens on ambiguity.
        margin=abs(v2[1]-v2[0]);use=margin<a.gate_margin
        fail['Adaptive nested']=int(l4 if use else l2)^y;wall['Adaptive nested']=shared[0]+w2+(w4 if use else 0);cpu['Adaptive nested']=shared[1]+t2+(t4 if use else 0)
        cert=False;gap=None
        if a.regime_bounds:
            rec('Pooled subspace MAP',lambda:rb.evaluate(cand,s,False)[0],shared,False)
            (lb,cert,gap),wb,tb=timed(lambda:rb.evaluate(cand,s,True));fail['Regime-bound MAP']=lb^y;wall['Regime-bound MAP']=wb+shared[0];cpu['Regime-bound MAP']=tb+shared[1]
        if wider:
            (l6,v6,_),w6,t6=timed(lambda:wider.evaluate(cand));name=f'Nested-{a.wider}';fail[name]=l6^y;wall[name]=w6+shared[0];cpu[name]=t6+shared[1]
        return dict(fail=fail,wall_ms=wall,cpu_ms=cpu,expanded=int(use),map_certified=int(cert),map_gap=gap,jscc_margin=float(margin),nested_margin=float(abs(v4[1]-v4[0])))
    # Exclude all JIT and warmup from measured times. Independent warmup RNG.
    tw=time.perf_counter();e,s=draw(0,np.random.default_rng(seed+231912));one(s,int(c.logical_label(e)),-1,0);warm=time.perf_counter()-tw
    groups=[];old=json.loads(Path(a.replay).read_text()) if a.replay else None
    for k in range(4):
        rows=[]
        for i in range(original_n):
            e,s=draw(k,rng)
            if i>=n:continue
            row=one(s,int(c.logical_label(e)),i,k)
            if old:
                for x,y in [('BP+OSD0','BP+OSD0'),('PLCD','PLCD')]:assert row['fail'][x]==old['groups'][k][i][y],(d,k,i,x)
                row['legacy_jscc_match']=int(row['fail']['JSCC']==old['groups'][k][i]['Joint union coherent'])
            rows.append(row)
        groups.append(rows)
        result=dict(d=d,seed=seed,n=n,original_n=original_n,p=p,r=r,rt=rt,target_family=family,groups=groups,mwpm_backend=mw_backend,setup_seconds=setup,warmup_seconds=warm,width=a.width,wider=a.wider,gate_margin=a.gate_margin,iterations=a.iters,sweeps=a.sweeps,regime_bounds=a.regime_bounds,fault_baselines=a.fault_baselines,official_ldpc=a.official_ldpc,replayed=bool(old),elapsed_seconds=time.perf_counter()-t0)
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(out);print(d,seed,k,round(result['elapsed_seconds'],2),flush=True)


def summarize(root):
    fs=[json.loads(f.read_text()) for f in sorted(Path(root).glob('d*_s*.json'))];fs=[f for f in fs if len(f['groups'])==4 and all(len(g)==f['n'] for g in f['groups'])];rows=[];comparisons=[];rng=np.random.default_rng(20261205)
    for d in sorted({f['d'] for f in fs}):
        ff=[f for f in fs if f['d']==d];names=sorted(set.intersection(*(set(f['groups'][0][0]['fail']) for f in ff)));n=ff[0]['n'];assert all(f['n']==n for f in ff);S=len(ff);w=Q.mean(0)
        F=np.array([[[[v['fail'][k] for k in names] for v in g] for g in f['groups']] for f in ff]);T=np.array([[[[v['wall_ms'][k] for k in names] for v in g] for g in f['groups']] for f in ff]);C=np.array([[[[v['cpu_ms'][k] for k in names] for v in g] for g in f['groups']] for f in ff]);R=100*Q@F.mean((0,2));T=T.reshape(-1,len(names));C=C.reshape(-1,len(names))
        for j,k in enumerate(names):rows.append(dict(d=d,method=k,seeds=S,physical_trials=S*4*n,avg_ler_pct=R[:,j].mean(),worst_ler_pct=R[:,j].max(),mean_wall_ms=T[:,j].mean(),median_wall_ms=np.median(T[:,j]),p95_wall_ms=np.quantile(T[:,j],.95),mean_cpu_ms=C[:,j].mean(),median_cpu_ms=np.median(C[:,j]),p95_cpu_ms=np.quantile(C[:,j],.95),mwpm_backend=ff[0]['mwpm_backend'],expansion_fraction=np.mean([v['expanded'] for f in ff for g in f['groups'] for v in g]) if k=='Adaptive nested' else ''))
        for proposed in [k for k in names if k.startswith('Nested-') or k in ('Adaptive nested','Regime-bound MAP')]:
            i=names.index(proposed)
            for baseline in ['JSCC','JRA','MWPM','Fixed KL-DRO','BP+OSD0','Pooled subspace MAP']:
                if baseline not in names:continue
                j=names.index(baseline);delta=F[:,:,:,j]-F[:,:,:,i];D=100*delta.mean(2)@w;bs=[]
                for _ in range(20):
                    ss=rng.integers(0,S,(250,S,1,1));ix=rng.integers(0,n,(250,S,4,n));sample=delta[ss,np.arange(4)[None,None,:,None],ix];bs.extend((sample.mean(3)@w).mean(1)*100)
                lo,hi=np.quantile(bs,[.025,.975]);comparisons.append(dict(d=d,proposed=proposed,baseline=baseline,delta_pp=D.mean(),ci_low=lo,ci_high=hi,seed_wins=int((D>1e-10).sum()),seed_ties=int((abs(D)<=1e-10).sum()),different_decisions=int(np.count_nonzero(delta))))
    if not rows:raise RuntimeError('No completed runs')
    for name,rr in [('summary.csv',rows),('paired.csv',comparisons)]:
        if rr:
            with open(Path(root)/name,'w',newline='') as f:wr=csv.DictWriter(f,fieldnames=list(rr[0]));wr.writeheader();wr.writerows(rr)
    print('Complete jobs:',len(fs),'summary:',Path(root)/'summary.csv',flush=True)

def args_common(p):
    p.add_argument('--p',type=float,default=.10);p.add_argument('--r',type=float,default=.095);p.add_argument('--rt',type=float,default=.099);p.add_argument('--target-family',default='sparse',choices=['sparse','full','mixed']);p.add_argument('--iters',type=int,default=12);p.add_argument('--sweeps',type=int,default=3);p.add_argument('--width',type=int,default=4);p.add_argument('--wider',type=int,default=0);p.add_argument('--gate-margin',type=float,default=2.0);p.add_argument('--mwpm',choices=['required','auto','off'],default='required');p.add_argument('--fault-baselines',action='store_true');p.add_argument('--official-ldpc',action='store_true');p.add_argument('--regime-bounds',action='store_true')

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);s=sub.add_parser('single');args_common(s);s.add_argument('--d',type=int,required=True);s.add_argument('--seed',type=int,required=True);s.add_argument('--n',type=int,required=True);s.add_argument('--original-n',type=int);s.add_argument('--replay');s.add_argument('--out',required=True)
    b=sub.add_parser('run');args_common(b);b.add_argument('--distances',type=int,nargs='+',default=[3,7,15,19]);b.add_argument('--seeds',type=int,nargs='+',default=[5101,5107,5113,5119,5123]);b.add_argument('--shots-per-group',type=int,default=100);b.add_argument('--workers',type=int,default=1);b.add_argument('--out',required=True);b.add_argument('--replay-dir');b.add_argument('--resume',action='store_true');v=sub.add_parser('summarize');v.add_argument('folder');a=p.parse_args()
    if a.cmd=='single':run(a);return
    if a.cmd=='summarize':summarize(a.folder);return
    if a.mwpm=='required':
        import pymatching
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True);jobs=[]
    for d in a.distances:
        for seed in a.seeds:
            n=a.shots_per_group;orig=n;replay=None
            if a.replay_dir:
                replay=Path(a.replay_dir)/f'd{d}_s{seed}.json';old=json.loads(replay.read_text());orig=old['n'];n=min(n,orig)
                assert (old['p'],old['r'],old['rt'],old['target_family'])==(a.p,a.r,a.rt,a.target_family)
            dst=root/f'd{d}_s{seed}.json';cmd=[sys.executable,str(Path(__file__).resolve()),'single','--d',str(d),'--seed',str(seed),'--n',str(n),'--original-n',str(orig),'--out',str(dst)]
            for key in ['p','r','rt','target_family','iters','sweeps','width','wider','gate_margin','mwpm']:cmd.extend(['--'+key.replace('_','-'),str(getattr(a,key))])
            for key in ['fault_baselines','official_ldpc','regime_bounds']:
                if getattr(a,key):cmd.append('--'+key.replace('_','-'))
            if replay:cmd.extend(['--replay',str(replay)])
            jobs.append((dst,cmd))
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def go(job):
        dst,cmd=job
        if dst.exists():
            if not a.resume:raise FileExistsError(f'{dst}; use a fresh output directory')
            old=json.loads(dst.read_text());expected=dict(zip(cmd[3::2],cmd[4::2]))
            if len(old['groups'])==4:
                if a.mwpm=='required' and not old['mwpm_backend'].startswith('PyMatching'):raise ValueError('Cannot resume without required MWPM; use a new directory')
                if old.get('fault_baselines',False)!=a.fault_baselines or old.get('official_ldpc',False)!=a.official_ldpc:raise ValueError('Cannot resume: external baseline flags changed')
                if old['n']!=int(cmd[cmd.index('--n')+1]) or old['original_n']!=int(cmd[cmd.index('--original-n')+1]) or old.get('regime_bounds',False)!=a.regime_bounds:raise ValueError('Cannot resume: trial count or algorithm changed')
                for k in ['p','r','rt','target_family','width','wider','gate_margin','iterations','sweeps']:
                    arg='iters' if k=='iterations' else k
                    if old[k]!=getattr(a,arg):raise ValueError(f'Cannot resume: {k} changed')
                return 0
        with open(dst.with_suffix('.log'),'w') as log:rc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        print(dst.stem,'returncode',rc,flush=True);return rc
    with ThreadPoolExecutor(a.workers) as ex:rcs=list(ex.map(go,jobs))
    summarize(root)
    if any(rcs):raise SystemExit('Some jobs failed; inspect .log files. Summary contains completed jobs only.')
if __name__=='__main__':main()
