"""Strict rank-one normalization and global physical mass derivative pairing."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from global_eigen_residual import trial,pi_bounds,interval_add,interval_mul,interval_const,absupper
from path_rational import log8_interval,conv,add,scale,ceil_sqrt,ceil_frac,req
from verify_base_residual import polynomial_interval

def complex_pair(q,p,D,rateq,ratep,lo,hi,pilo,pihi):
    # Real/imag of <p,M q>, where M comprises the fluid mass and I=5.
    ss=[];hh=[]
    for k,pairs in enumerate((((0,0,1),(1,1,1)),((1,0,1),(0,1,-1)))):
        c0=F(0);c1=0;h=0
        for iq,ip,sg in pairs:
            h+=sg*rateq[iq]*ratep[ip]
            for m in range(len(q[iq])):
                R,T=q[iq][m][:2];A,B=p[ip][m][:2];c=add(conv(R,A),conv(T,B));w=(2 if m==0 else 1)*sg
                for j,v in enumerate(c):
                    if j==0:c1+=w*v
                    elif v:c0+=w*F(v,j)*(8**j-1)
        f=polynomial_interval([c0,F(c1)],lo,hi);f=(f[0]/(D*D),f[1]/(D*D));m=interval_mul((pilo,pihi),f);hv=F(h,D*D);ss.append(interval_add(m,interval_const(5*hv)));hh.append(hv)
    return ss,hh

def derivative_pair(w):
    q,D,rq,psq=trial(w,'primal');p,E,rp,psp=trial(w,'adjoint');req(D==E,'common exact trial denominator');lo,hi=log8_interval(2200);pilo,pihi=pi_bounds()
    mm,hh=complex_pair(q,p,D,rq,rp,lo,hi,pilo,pihi);x,y=F(w['lambda_real']),F(w['lambda_imag']);u=x/(x*x+y*y);v=-y/(x*x+y*y);sr=-F(5,4)*(u*u-v*v);si=-F(5,4)*2*u*v
    dr=interval_add(mm[0],interval_const(sr*hh[0]-si*hh[1]));di=interval_add(mm[1],interval_const(sr*hh[1]+si*hh[0]));return dr,di,mm,hh

def rat_bounds(z,d=18):return [str(-ceil_frac(-z[0],d)),str(ceil_frac(z[1],d))]

def solve_coords(T,m,r):
    import numpy as np
    import scipy.linalg as la
    from rounding import norm_ball,minus,exact,mm,up,pm
    # T is an exact dyadic invertible whitening witness. Use a verified
    # approximate inverse plus a residual interval, independent of solve.
    R=la.solve(T,np.eye(len(T)),check_finite=False);defect=norm_ball(minus(exact(np.eye(len(T))),mm(exact(R),exact(T))));req(defect<1,'dyadic T inverse defect')
    Rn=norm_ball(exact(R));inv=float(up(Rn/math.nextafter(1-defect,-math.inf)));c=la.solve(T,m,check_finite=False)
    res=minus((m,r),mm(exact(T),exact(c)));e=float(pm(inv,norm_ball(res)));return c,e

def norm_rect(m,e):
    # Exact dyadic center, Euclidean disk error e; report magnitude lower/upper.
    rr=F.from_float(float(m.real));ii=F.from_float(float(m.imag));er=F.from_float(float(e));p=rr*rr+ii*ii;u=ceil_sqrt(p,18);l=max(F(0),u-F(1,10**18));return max(F(0),l-er),u+er

def main(a):
    import numpy as np
    from rounding import sqrt_up
    from complex_bounds import cf,cmul,ceil_rat
    from cert_sine_gram import fsum,fprod
    from normalize_pencil import get_blocks
    from finite_schur import digest
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();d=json.loads(a.layout.read_text(encoding='utf8'));w=json.loads(a.witness.read_text(encoding='utf8'));st=json.loads((a.projection/'status.json').read_text(encoding='utf8'));pc=json.loads((a.design/'status.json').read_text(encoding='utf8'))
    req(st['layout_sha256']==digest(a.layout) and st['witness_sha256']==digest(a.witness) and st['projection_sha256']==digest(a.projection/'raw-projection.npz') and pc['witness_sha256']==digest(a.design/'witness.npz'),'projection/design identity')
    with np.load(a.design/'witness.npz',allow_pickle=False) as z:b=z['b'];v=z['v'];Tm=z['Tmean']
    with np.load(a.projection/'raw-projection.npz',allow_pickle=False) as z:m=z['mid'];r=z['rad']
    N=len(b);old=np.load(a.old,allow_pickle=False);blocks=get_blocks(d,old);blocks.append((np.arange(d['dimension'],N),Tm));c=np.zeros((N,4));errors=[0.]*4
    for ids,T in blocks:
        for j in range(4):
            x,e=solve_coords(T,m[j,ids,None],r[j,ids,None]);c[ids,j]=x[:,0];errors[j]=fsum(errors[j],fprod(e,e))
    cq=c[:,0]+1j*c[:,1];cp=c[:,2]+1j*c[:,3];eq=sqrt_up(fsum(errors[0],errors[1]));ep=sqrt_up(fsum(errors[2],errors[3]));a0,e0=cmul(v.conj()[None,:],cq[:,None]);b0,e1=cmul(cp.conj()[None,:],b[:,None]);ae=fsum(e0,fprod(cf(v),eq));be=fsum(e1,fprod(cf(b),ep));al,au=norm_rect(a0[0,0],ae);bl,bu=norm_rect(b0[0,0],be);req(al>0 and bl>0,'nonzero strict rank pairings')
    dr,di,mm,hh=derivative_pair(w);nl=ceil_sqrt(max(F(0),min(abs(dr[0]),abs(dr[1])) if dr[0]*dr[1]>0 else F(0))**2+max(F(0),min(abs(di[0]),abs(di[1])) if di[0]*di[1]>0 else F(0))**2,18)-F(1,10**18)
    nu=ceil_sqrt(absupper(dr)**2+absupper(di)**2,18);out={'classification':'RIGOROUS_GLOBAL_RANK_PAIRINGS_AND_PHYSICAL_LAMBDA_DERIVATIVE_NUMERATOR','s':w['s'],'witness_sha256':digest(a.witness),'design_sha256':pc['witness_sha256'],'projection_sha256':st['projection_sha256'],
       'ell_q_center':[float(a0[0,0].real),float(a0[0,0].imag)],'ell_q_error_upper':str(ceil_rat(ae,15)),'ell_q_abs_lower':str(-ceil_frac(-al,15)),'ell_q_abs_upper':str(ceil_frac(au,15)),
       'p_b_center':[float(b0[0,0].real),float(b0[0,0].imag)],'p_b_error_upper':str(ceil_rat(be,15)),'p_b_abs_lower':str(-ceil_frac(-bl,15)),'p_b_abs_upper':str(ceil_frac(bu,15)),
       'mass_pair_real_interval':rat_bounds(mm[0]),'mass_pair_imag_interval':rat_bounds(mm[1]),'trace_pair_real':str(hh[0]),'trace_pair_imag':str(hh[1]),
       'derivative_numerator_real_interval':rat_bounds(dr),'derivative_numerator_imag_interval':rat_bounds(di),'derivative_numerator_abs_lower':str(-ceil_frac(-max(F(0),nl),15)),
       'derivative_numerator_abs_upper':str(ceil_frac(nu,15)),'normalized_derivative_magnitude_lower':str(-ceil_frac(-max(F(0),nl)/(au*bu),12)),
       'normalized_derivative_magnitude_upper':str(ceil_frac(nu/(al*bl),12)),'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS pair',w['s'],out['ell_q_abs_lower'],out['p_b_abs_lower'],out['normalized_derivative_magnitude_lower'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--witness',type=Path,required=True);p.add_argument('--projection',type=Path,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
