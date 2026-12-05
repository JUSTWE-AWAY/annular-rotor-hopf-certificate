"""Finite dyadic primal/adjoint response witnesses near physical eigen roots.

The Newton iterate is floating and only selects a dyadic λ center. The
finite residual bounds and corrected scalar/derivative are then enclosed
using the exact Galerkin form intervals. Continuous tail residuals are
additional and not claimed by this program.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from complex_bounds import cf,cmul,csum,ceil_rat,reim_op_radius
from cert_sine_gram import fsum,fprod
from finite_schur import digest,rational_ball
from odd_design import load
from normalize_pencil import get_blocks
from path_rational import nu

def cinv(x,y):
    d=x*x+y*y;req(d>0,'nonzero spectral point');return x/d,-y/d

def scalarprod(z,w):
    x,e=cmul(z.conj().reshape(1,-1),w.reshape(-1,1));return complex(x[0,0]),e

def matrix_at(A,M,H,D,derr,x,y):
    u,v=cinv(x,y);k=F(5,4)
    R=plus(plus(A,times(M,rational_ball(x))),times(H,rational_ball(k*u)))
    I=plus(times(M,rational_ball(y)),times(H,rational_ball(k*v)))
    S,ee=csum(R[0]+1j*I[0],D);rad=fsum(reim_op_radius(R[1],I[1]),fsum(derr,ee))
    dr=minus(M,times(H,rational_ball(k*(u*u-v*v))));di=times(H,rational_ball(-2*k*u*v));der=dr[0]+1j*di[0];de=reim_op_radius(dr[1],di[1])
    return S,rad,der,de

def vec_res(S,sr,b,x):
    z,e=cmul(S,x[:,None]);r,ee=csum(b[:,None],-z);de=fsum(fsum(e,ee),fprod(sr,cf(x)));return r[:,0],de,fsum(cf(r),de)

def main(a):
    start=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True);s=F(a.s);p=json.loads((a.design/'status.json').read_text(encoding='utf8'));req(p['witness_sha256']==digest(a.design/'witness.npz'),'rank one identity')
    G,C,M,H,eta,Tmean,st=load(a,s);N=len(eta)
    with np.load(a.design/'witness.npz',allow_pickle=False) as z:b=z['b'];v=z['v']
    A=plus(plus(C,times(G,rational_ball(nu(s)))),times(H,rational_ball(F(1,5))));del C
    D,de=cmul(b[:,None],v.conj()[None,:]);k=1.25;hist=[];la0=complex(float(F(a.start_real)),float(F(a.start_imag)))
    for _ in range(9):
        S=A[0]+la0*M[0]+(k/la0)*H[0]+D;lu=la.lu_factor(S,check_finite=False);w=la.lu_solve(lu,b,check_finite=False);z=la.lu_solve(lu,v,trans=2,check_finite=False)
        chi=1-np.vdot(v,w);der=np.vdot(z,(M[0]-(k/la0**2)*H[0])@w);hist.append([float(la0.real),float(la0.imag),float(abs(chi)),float(abs(der))]);step=chi/der
        print('s',s,'finite Newton',hist[-1],flush=True);la0-=step
        if abs(step)<1e-12:break
    else:raise RuntimeError('finite scalar Newton did not converge')
    del S,lu,w,z
    den=1<<48;x=F(round(la0.real*den),den);y=F(round(la0.imag*den),den)
    S,sr,Ap,apr=matrix_at(A,M,H,D,de,x,y);lu=la.lu_factor(S,check_finite=False);w=la.lu_solve(lu,b,check_finite=False);z=la.lu_solve(lu,v,trans=2,check_finite=False);del lu
    rw,rwe,rwn=vec_res(S,sr,b,w);rz,rze,rzn=vec_res(S.conj().T,sr,v,z)
    vv,ve=scalarprod(v,w);zz,ze=scalarprod(z,rw);chi=1-vv-zz;vabs=fsum(abs(vv.real),abs(vv.imag));zabs=fsum(abs(zz.real),abs(zz.imag));chie=fsum(fsum(ve,ze),fsum(fprod(cf(z),rwe),fprod(2.**-49,fsum(1.,fsum(vabs,zabs)))))
    d0,e0=cmul(Ap,w[:,None]);der,e1=scalarprod(z,d0[:,0]);dere=fsum(e1,fprod(cf(z),fsum(e0,fprod(apr,cf(w)))))
    # finite parameter slope is only diagnostic at this point; derivative
    # intervals of the true base are a separate continuous problem.
    dc=np.zeros_like(A[0]);
    for j in range(5):
        wp=4*((math.comb(3,j-1)*s**(j-1)*(1-s)**(4-j) if j>=1 else 0)-(math.comb(3,j)*s**j*(1-s)**(3-j) if j<=3 else 0))
        with np.load(a.dev[j]/'normalized.npz',allow_pickle=False) as v0:dc+=float(wp)*v0['C']
    dc+=float(F(2,78)-F(2,77))*G[0];ds=np.vdot(z,dc@w);slope=-ds/der;del dc,A,G,M,H,D,S,Ap
    eps=p['gram_defect_upper'];gu=sqrt_up(float(pa(1.,eps)));gl=math.nextafter(1-eps,-math.inf);gld=math.nextafter(math.sqrt(gl),-math.inf);req(F.from_float(gld)**2<=F.from_float(gl),'energy conversion')
    d=json.loads(a.layout.read_text(encoding='utf8'));old=np.load(a.old,allow_pickle=False);blocks=get_blocks(d,old);blocks.append((np.arange(d['dimension'],N),Tmean));raw=np.zeros((N,2),complex);rr=np.zeros((N,2));ri=np.zeros((N,2));Q=np.column_stack((w,z))
    for ids,T in blocks:
        a1,a2=mm(exact(T),exact(Q[ids].real));b1,b2=mm(exact(T),exact(Q[ids].imag));raw[ids]=a1+1j*b1;rr[ids]=a2;ri[ids]=b2
    f=a.out/'responses.npz';np.savez_compressed(f,w=w,z=z,raw=raw,raw_re_radius=rr,raw_im_radius=ri)
    out={'classification':'FINITE_DYADIC_PRIMAL_ADJOINT_SPECTRAL_RESPONSE_WITNESSES_ONLY','s':str(s),'lambda_real':str(x),'lambda_imag':str(y),'lambda_display':[float(x),float(y)],
       'finite_corrected_chi_center':[float(chi.real),float(chi.imag)],'finite_corrected_chi_error_upper':str(ceil_rat(chie,15)),
       'finite_chi_lambda_derivative_center':[float(der.real),float(der.imag)],'finite_chi_lambda_derivative_error_upper':str(ceil_rat(dere,13)),
       'finite_lambda_slope_floating':[float(slope.real),float(slope.imag)],'finite_chi_s_floating':[float(ds.real),float(ds.imag)],
       'primal_P_residual_energy_upper':str(ceil_rat(float(up(rwn/gld)),15)),'adjoint_P_residual_energy_upper':str(ceil_rat(float(up(rzn/gld)),15)),
       'primal_energy_norm_upper':str(ceil_rat(float(pm(gu,cf(w))),9)),'adjoint_energy_norm_upper':str(ceil_rat(float(pm(gu,cf(z))),9)),
       'b_dual_energy_norm_upper':str(ceil_rat(float(up(cf(b)/gld)),12)),'ell_dual_energy_norm_upper':str(ceil_rat(float(up(cf(v)/gld)),12)),
       'exact_interval_S_operator_error':sr,'newton_history_floating':hist,'design_sha256':p['witness_sha256'],'responses_sha256':digest(f),'elapsed_seconds':time.perf_counter()-start}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('finite spectral center',out['lambda_display'],'slope',out['finite_lambda_slope_floating'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--odd',type=Path,required=True);p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--s',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--start-real',default='0');p.add_argument('--start-imag',default='6133/10000');main(p.parse_args())
