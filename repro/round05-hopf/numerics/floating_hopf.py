"""Floating first Lyapunov coefficient diagnostic, not a Hopf certificate."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy
import scipy.linalg as la
import scipy.sparse.linalg as sla
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round02-continuum'/'numerics'))
from path_rational import at,digest,nu
from spectral_base import basis,lift
from matrixfree_base import Flow

def fields_base(x,r,ang):
    m=np.arange(1,len(x)+1)[:,None];B,Bt,Btt=basis(r,x.shape[1]);b=x@B.T;bt=x@Bt.T;btt=x@Btt.T
    for y,z in zip((b,bt,btt),lift(r)):y[0]+=z[:,0]
    R=m*b/r;T=-bt/r;Rt=m*(bt-b)/r;Tt=-(btt-bt)/r;C=np.cos(m*ang);S=np.sin(m*ang)
    return C.T@R,S.T@T,C.T@Rt,S.T@Tt,(-m*S).T@R,(m*C).T@T

def coeff_rows(w,lab):
    D=float(1<<w['coefficient_bits']);return [np.array([complex(v[0]/D,v[1]/D) for v in row]) for row in w[lab]]

def fields_odd(rows,r,ang):
    M=len(rows)-1;N=len(rows[0])-1;m=np.arange(1,M+1)[:,None];B,Bt,Btt=basis(r,N);c=np.array(rows[1:]);b=c@B.T;bt=c@Bt.T;btt=c@Btt.T;R=m*b/r;T=bt/r;Rt=m*(bt-b)/r;Tt=(btt-bt)/r
    C=np.cos(m*ang);S=np.sin(m*ang);xi=(2*r-9)/7;P=np.polynomial.legendre.legvander(xi,N+1);n=np.arange(1,N+1);H=(P[:,n+1]-P[:,n-1])/(2*n+1);Ht=r[:,None]*(2/7)*P[:,n]
    w=rows[0][0]*(64/r-r)/63+H@rows[0][1:];wt=rows[0][0]*(-64/r-r)/63+Ht@rows[0][1:]
    return S.T@R,C.T@T+w,S.T@Rt,C.T@Tt+wt,(m*C).T@R,(-m*S).T@T

def conv(a,b):
    u,v=a[:2];R,T,Rt,Tt,Ra,Ta=b
    return u*Rt+v*Ra-v*T,u*Tt+v*Ta+v*R

def adjforce(a,b):
    U,V,Ut,Vt,Ua,Va=a;R,T,Rt,Tt,Ra,Ta=b
    return -U*Rt-V*Ra+Ut*R+(V+Vt)*T,-U*Tt-V*Ta+(Ua-2*V)*R+(Va+U)*T

def plus(a,b):return tuple(x+y for x,y in zip(a,b))
def conj(a):return tuple(x.conj() for x in a)
def scalar(a,c):return tuple(c*x for x in a)

def main(a):
    if a.out.exists():raise RuntimeError('fresh output')
    a.out.mkdir(parents=True);start=time.perf_counter();w=json.loads(a.witness.read_text(encoding='utf8'));p=json.loads(a.path.read_text(encoding='utf8'));s=F(w['s']);vis=float(nu(s));om=float(F(w['lambda_imag']));base=at(p,s)
    xf=np.array(base['coefficients'],float)/float(1<<base['coefficient_bits']);qrow=coeff_rows(w,'primal');prow=coeff_rows(w,'adjoint');f=Flow(a.M,a.N,max(2*a.N+32,2*p['N']+20,2*w['N']+20));r=f.r;Q=2*max(p['M'],w['M'],a.M)+max(p['M'],w['M'],a.M)+7;ang=.017+2*np.pi*np.arange(Q)/Q
    mm=np.arange(1,a.M+1)[:,None];f.C=np.cos(mm*ang);f.S=np.sin(mm*ang);f.dC=-mm*f.S;f.dS=mm*f.C;f.wr=f.wt*r*(2*np.pi/Q)
    base_fields=fields_base(xf,r,ang);q=fields_odd(qrow,r,ang);pfield=fields_odd(prow,r,ang);qc=conj(q)
    W=[]
    for m in range(1,a.M+1):
        R=m*f.rb;T=f.tb;raw=np.pi*(R.T@((f.wt*r*r)[:,None]*R)+T.T@((f.wt*r*r)[:,None]*T));W.append(f.Li[m-1]@raw@f.Li[m-1].T)
    W=np.array(W)
    def proj(a):return f.to_white(f.project(*a))
    F11=proj(plus(conv(q,qc),conv(qc,q)));F20=2*proj(conv(q,q));req=[]
    def act(y,z,ad=False):
        x=y.reshape(a.M,a.N)
        L=vis*x+proj(adjforce(base_fields,f.fields(f.from_white(x),False))) if ad else vis*f.j_action(x,base_fields,vis)
        lin=L+z*(W@x[...,None])[...,0];return lin.ravel()/vis
    def solve(z,rhs,ad=False):
        hist=[];op=sla.LinearOperator((f.size,f.size),dtype=np.complex128,matvec=lambda y:act(y,z,ad));x,info=sla.gmres(op,rhs.ravel()/vis,rtol=3e-11,atol=1e-14,restart=160,maxiter=30,callback=lambda k:hist.append(float(k)),callback_type='pr_norm');rr=float(la.norm(op@x-rhs.ravel()/vis)*vis);req.append({'shift':[float(z.real),float(z.imag)],'adjoint':ad,'iters':len(hist),'info':int(info),'explicit_residual':rr,'energy_norm':float(la.norm(x))});print(req[-1],flush=True)
        if info!=0 and rr>2e-10:raise RuntimeError('linear correction solve')
        return f.from_white(x.reshape(a.M,a.N))
    # With evolution quadratic B=-2 sym conv, the convention here is
    # h11=A_lin^-1 B(q,qbar)=L^-1 F11; h20=(2iomega-A_lin)^-1 B(q,q)=- (L+2iomega M)^-1 F20.
    h11=solve(0j,F11);h20=solve(2j*om,-F20);z11=f.fields(h11,False);z20=f.fields(h20,False)
    # These additional adjoint even responses are for the scalar, not
    # generic inverse-times-error, Lyapunov enclosure.
    f11=proj(adjforce(q,conj(pfield)));f20=proj(adjforce(qc,conj(pfield)))
    p11=solve(0j,f11.conj(),True);p20=solve(-2j*om,f20.conj(),True)
    g=plus(scalar(plus(conv(q,z11),conv(z11,q)),2),scalar(plus(conv(qc,z20),conv(z20,qc)),-1))
    pair=np.sum((pfield[0].conj()*g[0]+pfield[1].conj()*g[1])*f.wr[None,:]);eta=qrow[0][0]*prow[0][0].conjugate()
    D=np.sum((pfield[0].conj()*q[0]+pfield[1].conj()*q[1])*(f.wr*r)[None,:])+5*eta-1.25/(1j*om)**2*eta
    chk=2*np.sum(f11*f.coeff_to_white(h11))-np.sum(f20*f.coeff_to_white(h20));
    if abs(chk-pair)>2e-9*max(1.,abs(pair)):raise RuntimeError('scalar adjoint functional sign/normalization audit')
    l1=(pair/D).real/(2*om);print('FLOATING l1',l1,'pair',pair,'D',D,'adjoint scalar audit',abs(chk-pair),flush=True)
    bits=74;den=1<<bits
    def ints(x):return [[[int(round(v.real*den)),int(round(v.imag*den))] for v in row] for row in x]
    out={'classification':'FLOATING_HOPF_NORMAL_FORM_DIAGNOSTIC_NO_NONDEGENERACY_OR_RESONANCE_CERTIFICATE','s':str(s),'Re':2/vis,'omega':om,'M':a.M,'N':a.N,'quadrature_angles':Q,'quadrature_radial':len(r),
       'eigen_witness_sha256':digest(a.witness),'base_path_sha256':digest(a.path),'F11_energy_dual_display':float(la.norm(F11)),'F20_energy_dual_display':float(la.norm(F20)),
       'linear_solves':req,'cubic_numerator_display':[float(pair.real),float(pair.imag)],'mass_pair_display':[float(D.real),float(D.imag)],'first_lyapunov_coefficient_display':float(l1),'adjoint_scalar_audit':float(abs(chk-pair)),
       'h_basis':'integrated-legendre-even-sine','coefficient_bits':bits,'h11':ints(h11),'h20':ints(h20),'z11':ints(p11),'z20':ints(p20),'versions':dict(numpy=np.__version__,scipy=scipy.__version__),'elapsed_seconds':time.perf_counter()-start}
    (a.out/'status.json').write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,required=True);p.add_argument('--witness',type=Path,required=True);p.add_argument('--M',type=int,default=80);p.add_argument('--N',type=int,default=64);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
