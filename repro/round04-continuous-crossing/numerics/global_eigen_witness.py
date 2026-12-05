"""Smooth high-order dyadic primal/adjoint eigenfunction witness generator.

All eigen computations here are floating diagnostics. The output contains
exact dyadic coefficients of globally smooth divergence-free polynomials
(plus the rational harmonic mean lift), not a claimed eigenpair.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy
import scipy.linalg as la
import scipy.sparse.linalg as sla
sys.dont_write_bytecode=True
from floating_branch import Odd
from path_rational import at,nu,digest

def eig_witness(A,B,shift):
    n=len(A);S=A.astype(complex)-shift*B;lu=la.lu_factor(S,check_finite=False);del S
    rng=np.random.default_rng(45386);v0=rng.normal(size=n).astype(complex)
    op=sla.LinearOperator((n,n),dtype=np.complex128,matvec=lambda v:la.lu_solve(lu,B@v,check_finite=False))
    va,qa=sla.eigs(op,k=2,which='LM',tol=3e-12,ncv=25,v0=v0,maxiter=1000);j=int(np.argmin(abs(1/va)));lam=shift+1/va[j];q=qa[:,j]
    op=sla.LinearOperator((n,n),dtype=np.complex128,matvec=lambda v:la.lu_solve(lu,B@v,trans=2,check_finite=False))
    vb,pb=sla.eigs(op,k=2,which='LM',tol=3e-12,ncv=25,v0=v0,maxiter=1000);p0=shift.conjugate()+1/vb;j=int(np.argmin(abs(p0-lam.conjugate())));p=pb[:,j];adj=p0[j]
    return complex(lam),q,p,complex(adj)

def raw(odd,q):
    return [T@q[sl] for sl,T in zip(odd.sl,odd.transforms)]

def integer(rows,bits):
    D=1<<bits;return [[[int(round(float(v.real)*D)),int(round(float(v.imag)*D))] for v in row] for row in rows]

def main(a):
    if a.out.exists():raise RuntimeError('fresh output')
    a.out.mkdir(parents=True);t0=time.perf_counter();s=F(a.s);u=at(json.loads(a.path.read_text(encoding='utf8')),s);x=np.array(u['coefficients'],float)/float(1<<u['coefficient_bits'])
    odd=Odd(a.M,a.N,max(2*a.N+32,2*u['N']+16,180));A,B,h=odd.pencil(x,2/float(nu(s)));lam,q,p,ad=eig_witness(A,B,complex(a.shift_real,a.shift_imag));
    q/=la.norm(q[:-1]);p/=la.norm(p[:-1]);rq=float(la.norm(A@q-lam*(B@q)));rp=float(la.norm(A.T@p-ad*(B@p)))
    print('global eigen',s,lam,ad,'finite residuals',rq,rp,flush=True)
    rr=raw(odd,q[:-1]);ra=raw(odd,p[:-1]);bits=a.bits;den=1<<56;cx=F(round(lam.real*den),den);cy=F(round(lam.imag*den),den)
    d={'classification':'EXACT_DYADIC_SMOOTH_EIGENFUNCTION_WITNESSES_FROM_FLOATING_GALERKIN','path_sha256':digest(a.path),'s':str(s),'nu':str(nu(s)),'R':8,
       'M':a.M,'N':a.N,'coefficient_bits':bits,'nonzero_basis':'integrated-legendre-in-physical-r-v1-negative-cosine-streamfunction',
       'mean_basis':'harmonic-lift-(64/r-r)/63-plus-integrated-P_n-n1-to-N','lambda_real':str(cx),'lambda_imag':str(cy),
       'primal':integer(rr,bits),'adjoint':integer(ra,bits),'diagnostics':{'lambda':[float(lam.real),float(lam.imag)],'adjoint_lambda':[float(ad.real),float(ad.imag)],'primal_finite_residual':rq,'adjoint_finite_residual':rp,'rotor_rate_magnitude':float(abs(h@q[:-1])),
        'angle_magnitude':float(abs(q[-1])),'energy_gram_defect_max':max(odd.norm_def)},'version':{'numpy':np.__version__,'scipy':scipy.__version__},'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'witness.json').write_text(json.dumps(d,separators=(',',':'))+'\n',encoding='utf8');print('saved',a.out,d['elapsed_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--path',type=Path,required=True);p.add_argument('--s',required=True);p.add_argument('--M',type=int,default=96);p.add_argument('--N',type=int,default=80);p.add_argument('--bits',type=int,default=76);p.add_argument('--out',type=Path,required=True);p.add_argument('--shift-real',type=float,default=0.);p.add_argument('--shift-imag',type=float,default=.6133);main(p.parse_args())
