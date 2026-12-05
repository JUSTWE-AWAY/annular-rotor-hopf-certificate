"""Rigorous continuous Q residuals of dyadic primal and adjoint responses.

Uses the exact energy projection and the same sine-dual geometry as the
odd mixed Gram. No dense Gram is needed for these two fixed vectors.
All positive angular orders up to 432 plus independent mean are covered;
all higher sine tails have analytic majorants. The base here is U_h(s),
not the unknown true equilibrium (add that perturbation separately).
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import kernel,series_check,frob,fsum,fprod
from complex_bounds import cf,cmul,csum,ceil_rat
from finite_schur import digest,rational_ball
from odd_force import coeffs,base_mix
from odd_mixed_gram import kernel0,extended,all_data

def mass_coeff(out,trial,S,r,x,major=False):
    same=(out[:,None]==trial[None,:]).astype(float);q=S.ndim==3
    if q:
        rr=S[None,:,3,:];tt=S[None,:,4,:];same=same[...,None];w=x*r
        a=same*w*rr;b=same*w*tt
        return np.stack((a.transpose(0,2,1),b.transpose(0,2,1)),axis=1)
    rr=S[None,:,3];tt=S[None,:,4]
    w=pm(x,r) if major else x*r
    a=pm(pm(same,w),rr) if major else same*w*rr;b=pm(pm(same,w),tt) if major else same*w*tt
    return np.stack((a,b),axis=1)

def radial_mass_abs(xb):return float(pa(abs(xb[0]),xb[1]))

def sources(out,trial,sm,sr,sa,bm,br,ba,mg,raw,rr,ri,x,y):
    n=len(trial);sp=series_check(sm,sr)
    bp=np.maximum(np.maximum(np.max(absup(bm,br),axis=-1),2.**-100),pm(np.max(br,axis=-1),2.**45));req(np.max(bp)<=2.**31 and np.all(br<=np.ldexp(bp,-45)[...,None]),'checked base error scale')
    rm=mg['r_mid'];rp=float(series_check(rm,mg['r_rad']));ra=float(mg['r_abs'][0]);xb=rational_ball(x);yb=rational_ball(y);xu=radial_mass_abs(xb);yu=radial_mass_abs(yb)
    ss,aa=coeffs(out,trial,sm,bm,rm,yb[0]);mm=mass_coeff(out,trial,sm,rm,xb[0]);pr=ss-aa+mm;ad=aa+mm;del ss,aa,mm
    s0,a0=coeffs(out,trial,sp,bp,rp,yu,True);m0=mass_coeff(out,trial,sp,rp,xu,True);pb=pa(pa(s0,a0),m0);ab=pa(a0,m0);del s0,a0,m0
    s1,a1=coeffs(out,trial,sa,ba,ra,yu,True);m1=mass_coeff(out,trial,sa,ra,xu,True);pba=pa(pa(s1,a1),m1);aba=pa(a1,m1);del s1,a1,m1
    outm=[];errs=[];bounds=[]
    for j,(C,B,A) in enumerate(((pr,pb,pba),(ad,ab,aba))):
        zeta=2.**-36;ce=fsum(fprod(sqrt_up(64.),fprod(zeta,frob(B))),fprod(FLOOR,C.size));rj=raw[:,j,None];rjr=rr[:,j,None];rji=ri[:,j,None];er=sqrt_up(float(pa(pm(frob(rjr),frob(rjr)),pm(frob(rji),frob(rji)))))
        C2=C.reshape(-1,n);z,e=cmul(C2,rj);ez=fsum(fsum(fprod(ce,fsum(cf(rj),er)),fprod(cf(C2),er)),e);outm.append(z.reshape(len(out),2,64));errs.append(ez)
        a=pa(pa(abs(rj.real),abs(rj.imag)),pa(rjr,rji));b=pmat(A.reshape(-1,n),a).reshape(len(out),2);bounds.append(b)
    return np.stack(outm,axis=-1),errs,np.stack(bounds,axis=-1)

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True)
    d=json.loads(a.layout.read_text(encoding='utf8'));sd=json.loads(a.sine_layout.read_text(encoding='utf8'));lh=digest(a.layout);sh=digest(a.sine_layout);req(sd['layout_sha256']==lh,'layout match')
    p=json.loads((a.response/'status.json').read_text(encoding='utf8'));req(p['responses_sha256']==digest(a.response/'responses.npz'),'response witness identity')
    with np.load(a.response/'responses.npz',allow_pickle=False) as z:raw=z['raw'];rr=z['raw_re_radius'];ri=z['raw_im_radius']
    s=F(p['s']);x=F(p['lambda_real']);y=F(p['lambda_imag']);req(y>0,'positive frequency center');N=d['dimension']+len(d['cells']);req(raw.shape==rr.shape==ri.shape==(N,2),'raw response layout')
    modes,total=extended(sd);DL=np.zeros((total,2),complex);shape,geoms,mean,dev,dh=all_data(a,lh,sh)
    lo=[0.,0.];laag=[0.,0.];hi2=[0.,0.];he=[0.,0.];ha=[0.,0.];nc=len(d['cells'])
    ranges=[(0,24),(24,48),(48,80),(80,112),(112,160),(160,208),(208,272),(272,336),(336,433)]
    for i in range(nc):
        with np.load(shape[i],allow_pickle=False) as z,np.load(geoms[i],allow_pickle=False) as gz,np.load(mean[i],allow_pickle=False) as mg:
            ids=np.concatenate((z['ids'],mg['ids']));trial=np.concatenate((z['modes'],np.zeros(len(mg['ids']),np.int32)));sm,sr,sa=(np.concatenate((z[k],mg[k])) for k in ('shape_mid','shape_rad','shape_abs'))
            bm,br,ba=base_mix(z,[p0[i] for p0 in dev],s)
            for l,r in ranges:
                out=np.arange(l,r);f,fe,ab=sources(out,trial,sm,sr,sa,bm,br,ba,mg,raw[ids],rr[ids],ri[ids],x,y);w_hi=[];km=0.;le=[0.,0.];lc=[0.,0.]
                for k,m in enumerate(out):
                    seg=next(v for v in modes[m]['segments'] if v['start']<=i<v['stop']);w_hi.append(seg['high_scale'])
                    if not seg['J']:continue
                    A,B,ka,kb,qf=kernel0(seg,gz) if m==0 else kernel(m,seg,gz);K=frob(np.concatenate((absup(A[0],A[1]),absup(B[0],B[1])),axis=1));km=max(km,K)
                    for j in (0,1):
                        F0=f[k,0,:,j,None];F1=f[k,1,:,j,None];p0,e0=cmul(A[0],F0);p1,e1=cmul(B[0],F1);v,e2=csum(p0,p1);v=v[:,0];laag[j]=fsum(laag[j],cf(v))
                        er=fsum(fsum(e0,e1),e2);er=fsum(er,fsum(fprod(frob(A[1]),cf(F0)),fprod(frob(B[1]),cf(F1))));le[j]=fsum(le[j],er)
                        er=fprod(qf,fsum(fprod(frob(ka),frob(np.atleast_1d(ab[k,0,j]))),fprod(frob(kb),frob(np.atleast_1d(ab[k,1,j])))));lc[j]=fsum(lc[j],er)
                        DL[seg['row0']:seg['row1'],j]+=v
                wh=np.asarray(w_hi);w=pm(wh[:,None],gz['wmass_upper'][None,:]);fw=f*w[:,None,:,None];qf,rmax,sqp=map(float,gz['analytic_scalars'])
                for j in (0,1):
                    lo[j]=fsum(lo[j],fsum(fsum(le[j],lc[j]),fprod(km,fe[j])));fn=cf(fw[...,j]);hi2[j]=fsum(hi2[j],fprod(fn,fn))
                    he[j]=fsum(he[j],fsum(fprod(float(np.max(w)),fe[j]),fsum(fprod(2.**-49,fn),fprod(FLOOR,4*fw[...,j].size))))
                    aa=frob(pm(ab[...,j],wh[:,None]));ha[j]=fsum(ha[j],fprod(qf,fprod(fprod(sqp,sqp),fprod(fprod(rmax,rmax),fprod(aa,aa)))))
        if i%8==7 or i==nc-1:print('response tail',s,'cell',i,'low errors',lo,'high errors',he,flush=True)
    result=[]
    for j in (0,1):
        lo[j]=fsum(lo[j],fsum(fprod(4*gamma(nc+2),laag[j]),fprod(FLOOR,4*DL.shape[0]*nc)));v=fsum(cf(DL[:,j]),lo[j]);w=fsum(sqrt_up(hi2[j]),he[j]);total0=sqrt_up(fsum(fsum(fprod(v,v),fprod(w,w)),ha[j]))
        result.append({'tail_upper':str(ceil_rat(total0,14)),'low_center_norm_upper':cf(DL[:,j]),'low_error_upper':lo[j],'high_center_norm_upper':sqrt_up(hi2[j]),'high_error_upper':he[j],'analytic_high_square_error':ha[j]})
    out={'classification':'RIGOROUS_CONTINUOUS_Q_RESPONSE_RESIDUALS_AT_PARAMETRIC_APPROXIMATE_BASE','s':str(s),'lambda_real':str(x),'lambda_imag':str(y),'response_sha256':p['responses_sha256'],
       'primal':result[0],'adjoint':result[1],'angular_modes':433,'low_sine_rows':DL.shape[0],'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS response tails',s,result[0]['tail_upper'],result[1]['tail_upper'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--sine-layout',type=Path,required=True);p.add_argument('--old-runs',type=Path,required=True);p.add_argument('--mean',type=Path,required=True)
    p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--response',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
