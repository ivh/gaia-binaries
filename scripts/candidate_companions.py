"""Strong companions that the orbit test of the planet candidates misses: does one orbit explain images and epoch astrometry, or is there an inner orbit besides?

    DZA_MAX_MBPS=1.6 uv run scripts/candidate_companions.py fetch     # -> data/faint/epoch_astrometry/
    uv run scripts/candidate_companions.py run                        # 3 processes, ~26 s per star -> data/planet_candidates/companions/, resumable
    uv run scripts/candidate_companions.py table                      # -> data/planet_candidates/companions.ecsv and a summary

Stars in selections/candidate_companions.ecsv: `missed` (69 red candidates, G = 13-17, expected size > 16 mas, not flagged, gain > 5) and `agree` (40 flagged pairs whose images agree with DR4). `turned` are the missed ones again, with the DR4 orbit
in their astrometry turned by 90 deg on the sky, i.e. an inner orbit that has nothing to do with the companion.
Shared orbit (h1): the relative orbit of the images also moves the photocentre; free are the mass fraction B and the five astrometric parameters. The centroid of a partly resolved pair comes from the LSF. Compared with a separate Kepler orbit
in the astrometry (dr4) and the images alone. `excess` = what the shared orbit costs in chi2, astrometry plus images (scaled by inflate(G)^2). The total mass is not constrained.
"""
import json,os,sys,time
for v in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS'):
    os.environ.setdefault(v,'1')
sys.path.insert(0,'scripts')
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, pyarrow.parquet as pq
from astropy.table import Table
from scipy.interpolate import RegularGridInterpolator
import candidate_orbits as C, fit_1d as F
LIST,EA,OUT=C.ROOT/'selections/candidate_companions.ecsv',C.ROOT/'data/faint/epoch_astrometry',C.D/'companions'
PASS=30  # excess: 40 of 40 known pairs lie below, 1 of 69 with a turned orbit
def read_ea(p):
    o=[]
    for r in pq.read_table(p).to_pylist():
        if r['parallax_factor_al'] is None: continue
        col=lambda k:np.array([np.nan if v is None else v for v in r[k][1:]],float)
        t,x,e,a=col('obs_time_tcb'),col('centroid_pos_al'),col('centroid_pos_error_al'),col('scan_pos_angle'); u=np.array([bool(v) for v in r['used_by_agis_al'][1:]]); ok=u&np.isfinite(x*e*a*t)&(e>0)&(abs(x)<2000)
        o+= [(10+t[i]*1e-9/86400/365.25+2000-C.F.TREF,x[i],e[i],np.radians(a[i]),r['parallax_factor_al']) for i in np.flatnonzero(ok)]
    t,x,e,a,pf=np.array(o).T; return SimpleNamespace(t=t,y=x,e=np.hypot(e,0.05),S=np.sin(a),C=np.cos(a),pf=pf)
def centroid_table(s):
    w=np.linspace(-400,400,81); b=np.linspace(.02,.98,25); g=np.arange(-9,9)*58.9+29.45 if s.X.shape[1]==18 else None
    n=np.abs(s.X-s.pk[:,None])<1e4; k=n.sum(1); m=int(np.median(k)); g=(np.arange(m)-(m-1)/2)*58.9
    L=np.repeat(s.L.mean(0)[None],len(w),0); q=SimpleNamespace(X=np.repeat(g[None],len(w),0),pk=np.zeros(len(w)),L=L,D=np.gradient(L,s.dx,axis=1),x=s.x,dx=s.dx)
    T=np.array([C.centroids(q,w,z/(1-z))-C.centroids(q,0*w,z/(1-z)) for z in b]); return RegularGridInterpolator((b,w),T,bounds_error=False,fill_value=None)
def proj(A,y): q=np.linalg.lstsq(A,y,rcond=None)[0]; return y-A@q,q
def joint(s,a,tab,x,soft,itmax=40,both=True):
    N=np.c_[a.S,a.C,a.pf,a.S*a.t,a.C*a.t]/a.e[:,None]; st=C.STEP_FREE; lam=1e-3; x=np.array(x,float)
    obs=SimpleNamespace(wS=a.S,wC=a.C,wt=a.t)
    def ast(x):
        w=C.by_thiele_innes(x,obs); c=tab(np.c_[np.full(len(w),x[7]),w]); return w,c
    def val(x):
        c,r,jw,jf=s.windows(C.by_thiele_innes(x,s),x[7]/(1-x[7])); J=[]; w,cc=ast(x); A=np.c_[N,-w/a.e]; ra,q=proj(A,(a.y-cc)/a.e); K=[]
        for i in range(8):
            d=np.zeros(8); d[i]=.01*st[i]
            J.append(jw*((C.by_thiele_innes(x+d,s)-C.by_thiele_innes(x-d,s))/(2*d[i]))[:,None] if i<7 else jf/(1-x[7])**2)
            wp,cp=ast(x+d); wm,cm=ast(x-d); K.append(proj(A,-((cp-cm)-q[5]*(wp-wm))/(2*d[i])/a.e)[0])
        J=np.array(J).reshape(8,-1); K=np.array(K); return c/soft**2+ra@ra, J@J.T/soft**2+K@K.T, J@r.ravel()/soft**2+K@ra, c, ra@ra, q
    v=val(x)
    for _ in range(itmax):
        d=-np.linalg.solve(v[1]+np.diag(lam*np.diag(v[1])+1e-12),v[2]); d*=min(1,1/max(abs(d/(15*st)).max(),1e-9)); n=x+d; n[7]=np.clip(n[7],.02,.98); u=val(n)
        if u[0]<v[0]:
            done=v[0]-u[0]<1e-2; x,v,lam=n,u,lam/5
            if done: break
        else:
            lam*=8
            if lam>1e8: break
    return dict(x=x,total=v[0],img=v[3],ast=v[4],B=v[5][5],plx=v[5][2]*1.0,pm=v[5][3:5])
def inner(a,base,y,P0):
    """Best Kepler orbit in the residual astrometry: circular periodogram, then e and T0 by least squares."""
    from scipy.optimize import least_squares
    A0=base/a.e[:,None]; y=y/a.e
    def res(q):
        X,Y=F.kepler(np.exp(q[0]),.95/(1+np.exp(-q[1])),q[2],a.t); return proj(np.c_[A0,np.c_[a.S*X,a.C*X,a.S*Y,a.C*Y]/a.e[:,None]],y)[0]
    P=np.exp(np.linspace(np.log(.1),np.log(7),160)); c=[(lambda r:r@r)(proj(np.c_[A0,np.c_[a.S*np.cos(h),a.C*np.cos(h),a.S*np.sin(h),a.C*np.sin(h)]/a.e[:,None]],y)[0]) for h in (2*np.pi*a.t/p for p in P)]
    best=[]; o=np.argsort(c)[:3]
    for p in [P0,*P[o]]:
        for e in (-2.,.3):
            for ph in (0,.33,.66):
                try: z=least_squares(res,[np.log(p),e,ph*p],x_scale=[.05,.5,.1*p],max_nfev=40); best.append((2*z.cost,np.exp(z.x[0]),.95/(1+np.exp(-z.x[1]))))
                except Exception: pass
    return min(best)
def one(j):
    sid,k,g,bp,orb=j; os.nice(10); t0=time.time(); s=C.star(C.ROOT/f'data/faint/candidates/{sid}.parquet',g,bp,True); a=read_ea(C.ROOT/f'data/faint/epoch_astrometry/{sid}.parquet'); tab=centroid_table(s); soft=C.inflate(g)
    N=np.c_[a.S,a.C,a.pf,a.S*a.t,a.C*a.t]; e0=a.e.copy()
    if k=='turned':  # an inner orbit unrelated to the companion: that of DR4 turned by 90 deg
        o=orb['x']; ti=C.thiele_innes(*o[:4]); tt=np.array([-ti[1],ti[0],-ti[3],ti[2]]); a.y=a.y+C.track(o[5],o[4],o[6],tt,a.S,a.C,a.t)-C.track(o[5],o[4],o[6],ti,a.S,a.C,a.t)
    # outliers and error scale from the DR4-type model
    c2,P2,e2=inner(a,N,a.y,orb['x'][5]); a.e=e0*np.sqrt(c2/(len(a.y)-12))
    r=proj(np.c_[N,a.S*a.t**2,a.C*a.t**2,a.S*a.t**3,a.C*a.t**3]/a.e[:,None],a.y/a.e)[0]; keep=abs(r)<max(6,4*np.median(abs(r))/.67)
    for n in ('t','y','e','S','C','pf'): setattr(a,n,getattr(a,n)[keep])
    N=N[keep]; e0=e0[keep]; c2,P2,e2=inner(a,N,a.y,orb['x'][5]); a.e=a.e*np.sqrt(c2/(len(a.y)-12)); 
    c0=(lambda r:r@r)(proj(N/a.e[:,None],a.y/a.e)[0]); c2=len(a.y)-12.
    # image-only orbits as starts
    st=[]
    for p in ((2.7,4.5,6,9,14,25) if k!='agree' else (orb['x'][5],)):
        q=F.orbit(s,np.random.default_rng([5,int(10*p)]),n=30,periods=(p,))[1]; f=F.ratio(q[-1]); st.append(np.r_[q[:7],f/(1+f)])
    e=np.clip(orb['x'][4],.02,.9); ti=C.thiele_innes(1,orb['x'][1]+np.pi,*orb['x'][2:4]); st+=[np.r_[np.log(orb['x'][5]),np.log(e/(C.EMAX-e)),orb['x'][6],z*ti,.45] for z in (20,45)]
    fits=[]
    for x in st:
        try: fits.append(joint(s,a,tab,x,soft,itmax=30)); 
        except np.linalg.LinAlgError: pass
    h1=min(fits,key=lambda z:z['total'])
    # images alone, for the outer star of a triple
    im=min((C.fit(s,C.by_thiele_innes,x,C.STEP_FREE) for x in st+[h1['x']]),key=lambda z:z['chi2'])
    obs=SimpleNamespace(wS=a.S,wC=a.C,wt=a.t); out={}
    for nm,x in (('img',im['x']),('h1',h1['x'])):
        w=C.by_thiele_innes(x,obs); cc=tab(np.c_[np.full(len(w),x[7]),w]); ra,q=proj(np.c_[N,-w]/a.e[:,None],(a.y-cc)/a.e); c3,P3,e3=inner(a,np.c_[N,-w],a.y-cc,orb['x'][5]); r5=proj(N/a.e[:,None],(a.y-cc+0*w)/a.e)[0]
        out|={f'{nm}_ast':ra@ra,f'{nm}_plus_inner':c3,f'{nm}_inner_P':P3,f'{nm}_inner_e':e3,f'{nm}_B':q[5]}
        if nm=='img':
            # how often would an unrelated orbit of this shape do as well: the image track turned on the sky
            T=[]
            for turn in range(20,180,20):
                cs,sn=np.cos(np.radians(turn)),np.sin(np.radians(turn)); z=x.copy(); z[3],z[4]=x[3]*cs-x[4]*sn,x[3]*sn+x[4]*cs; z[5],z[6]=x[5]*cs-x[6]*sn,x[5]*sn+x[6]*cs; wt=C.by_thiele_innes(z,obs); T.append((lambda r:r@r)(proj(np.c_[N,-wt]/a.e[:,None],(a.y-tab(np.c_[np.full(len(wt),x[7]),wt]))/a.e)[0]))
            out|=dict(turned_min=min(T),turned_med=float(np.median(T)))
    X=h1['x']; el=F.elements(np.r_[X[:7],0]); M=lambda pl:(el['a']/pl)**3/np.exp(2*X[0])
    return dict(source_id=sid,set=k,g=g,nobs=len(a.y),chi0=c0,dr4_chi=c2,dr4_refit_P=P2,h1_img=h1['img'],img_only=im['chi2'],soft=soft,h1_P=float(np.exp(X[0])),h1_e=el['e'],h1_a=el['a'],h1_beta=X[7],h1_plx=h1['plx'],h1_M=M(h1['plx']),dof_img=s.dof,sec=time.time()-t0)|out
def jobs():
    r=Table.read(LIST); o=C.orbits(); J=[(int(x['source_id']),str(x['set']),float(x['g']),float(x['bp_rp']),o[int(x['source_id'])]) for x in r]; return J+[(j[0],'turned',*j[2:]) for j in J if j[1]=='missed']
def fetch():
    import dza
    for i in Table.read(LIST)['source_id'].tolist():
        if not (EA/f'{i}.parquet').exists():
            dza.fetch('EpochAstrometry',[i],str(EA),columns=['source_id','transit_id','ra0','dec0','obs_time_tcb','centroid_pos_al','centroid_pos_error_al','scan_pos_angle','parallax_factor_al','used_by_agis_al'])
def run():
    OUT.mkdir(parents=True,exist_ok=True); J=[j for j in jobs() if not (OUT/f'{j[1]}_{j[0]}.json').exists()]; print(len(J),flush=True)
    with Pool(3) as p:
        for z in p.imap_unordered(one,J): (OUT/f"{z['set']}_{z['source_id']}.json").write_text(json.dumps(z,default=float))
def table():
    d=pd.DataFrame([json.loads(f.read_text()) for f in sorted(OUT.glob('*.json'))]); c=Table.read(C.D/'candidates.ecsv').to_pandas().set_index('source_id')
    d['excess']=(d.h1_ast-d.dr4_chi)/(d.dr4_chi/d.nobs)+(d.h1_img-d.img_only)/d.soft**2; d['mass_over_assumed']=d.h1_M/c.assumed_mass_msun.reindex(d.source_id).to_numpy(); d['dr4_P_yr']=c.period.reindex(d.source_id).to_numpy()/365.25; d['one_orbit']=d.excess<PASS
    Table.from_pandas(d.drop(columns='sec'),index=False).write(C.D/'companions.ecsv',overwrite=True)
    for k,x in d.groupby('set'):
        g=x[x.one_orbit]; print(f"{k}: {len(g)} of {len(x)} one orbit, median excess {x.excess.median():.0f}, total mass / assumed {np.round(np.quantile(g.mass_over_assumed,[.16,.5,.84]),2)}, P > 5.5 yr {(g.h1_P>5.5).sum()}, P > 1.1 x DR4 {(g.h1_P>1.1*g.dr4_P_yr).sum()}")
if __name__=='__main__':
    dict(fetch=fetch,run=run,table=table)[sys.argv[1]]()
