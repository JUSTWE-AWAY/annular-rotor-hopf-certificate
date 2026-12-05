"""Independent global polynomial velocity-pencils. EXPLORATORY ONLY.

No quadrature intervals, no infinite spectral inclusion. The base is either
solved matrix-free in the named reduced polynomial space or read exactly
from the frozen Re=77 file and evaluated as floating point. Both coupled and
locked-rotor discretizations use the same base and positive mass.
"""
import argparse,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
import scipy
import scipy.linalg as la
import scipy.sparse.linalg as sla

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
# On the school server the exact same dependencies may be staged locally.
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(ROOT/'round02-continuum'/'numerics'))
from spectral_base import basis,lift
from matrixfree_base import Flow


def coeffs(p):
    d=json.loads(p.read_text(encoding='utf8'))
    return np.array(d['coefficients'],dtype=float)/float(1<<d['coefficient_bits'])


def trig(m,k,n):
    s=int(m==k+n);d=int(m==abs(k-n) and k!=n)
    return s+d,d-s,s+(1 if n>k else -1)*d,s+(1 if k>n else -1)*d


class Odd:
    def __init__(self,M,N,nq):
        self.M=M;self.N=N;xi,ww=np.polynomial.legendre.leggauss(nq)
        self.r=r=4.5+3.5*xi;self.wr=wr=3.5*ww;w=wr/r
        self.B,self.Bt,self.Btt=basis(r,N)
        self.mode=[];self.mass=[];self.norm_def=[];self.transforms=[]
        # Separate harmonic wall lift, energy-orthogonal to zero-trace mean.
        wl=(64/r-r)/63;wlt=(-64/r-r)/63
        p=np.polynomial.legendre.legvander(xi,N+1)
        n=np.arange(1,N+1)
        # Integrated P_n; exact zero endpoints, no fixed circulation.
        b=(p[:,n+1]-p[:,n-1])/(2*n+1)
        bt=r[:,None]*(2/7)*p[:,n]
        b=np.column_stack((wl,b));bt=np.column_stack((wlt,bt))
        S=bt-b;G=2*np.pi*(S.T@(w[:,None]*S));W=np.zeros_like(G)
        W[0,0]=1/math.sqrt(G[0,0]);L=la.cholesky(G[1:,1:],lower=True)
        W[1:,1:]=la.solve_triangular(L.T,np.eye(N),lower=False)
        self.transforms.append(W.copy())
        self.norm_def.append(float(la.norm(W.T@G@W-np.eye(N+1),2)))
        self.mean=(b@W,bt@W);self.eta=np.zeros(N+1);self.eta[0]=W[0,0]
        self.mass.append(2*np.pi*(self.mean[0].T@((r*wr)[:,None]*self.mean[0])))
        for m in range(1,M+1):
            R=m*self.B/r[:,None]
            # The stored amplitudes are the even radial and tangential
            # ones, used physically as (R sin(m phi), -T cos(m phi)).
            T=-self.Bt/r[:,None];Rt=m*(self.Bt-self.B)/r[:,None]
            Tt=-(self.Btt-self.Bt)/r[:,None]
            shear=-m*R+Tt-T
            G=np.pi*(4*Rt.T@(w[:,None]*Rt)+shear.T@(w[:,None]*shear))
            L=la.cholesky(G,lower=True);W=la.solve_triangular(L.T,np.eye(N),lower=False)
            self.transforms.append(W.copy())
            self.norm_def.append(float(la.norm(W.T@G@W-np.eye(N),2)))
            R,T,Rt,Tt=[x@W for x in (R,T,Rt,Tt)]
            self.mode.append((R,T,Rt,Tt))
            self.mass.append(np.pi*(R.T@((r*wr)[:,None]*R)+T.T@((r*wr)[:,None]*T)))
        self.sl=[slice(0,N+1)]+[slice(m*N+1,(m+1)*N+1) for m in range(1,M+1)]
        self.size=(M+1)*N+1

    def base(self,x):
        mb,nb=x.shape;b,bt,btt=basis(self.r,nb);m=np.arange(1,mb+1)[:,None]
        z=x@b.T;zt=x@bt.T;ztt=x@btt.T
        for y,ls in zip((z,zt,ztt),lift(self.r)):y[0]+=ls[:,0]
        return (m*z/self.r,-zt/self.r,m*(zt-z)/self.r,-(ztt-zt)/self.r)

    def convection(self,x,scale=1.):
        U,V,Ut,Vt=self.base(x);mb=len(U);nw=self.wr[:,None]*np.pi/2
        C=np.zeros((self.size,self.size));w,wt=self.mean
        for m,(R,T,Rt,Tt) in enumerate(self.mode,1):
            s=self.sl[m]
            if m<=mb:
                u,v,ut,vt=[q[m-1,:,None] for q in (U,V,Ut,Vt)]
                C[s,self.sl[0]]=R.T@(2*nw*(-m*u-2*v)*w)-T.T@(2*nw*(u*wt+(m*v+u)*w))
                C[self.sl[0],s]=w.T@(2*nw*(-u*Tt-u*T+(vt+v)*R))
            for n,(q,p,qt,pt) in enumerate(self.mode,1):
                X=np.zeros_like(q);Y=np.zeros_like(p)
                for k in (abs(m-n),m+n):
                    if not 1<=k<=mb:continue
                    u,v,ut,vt=[a[k-1,:,None] for a in (U,V,Ut,Vt)]
                    cc,ss,cs,sc=trig(m,k,n)
                    X+=cs*(u*qt+ut*q)+sc*(n*v*q+(k*u+2*v)*p)
                    Y+=cc*(u*pt+(k*v+u)*p)-ss*((vt+v)*q+n*v*p)
                C[s,self.sl[n]]=R.T@(nw*X)+T.T@(nw*Y)
        return C*scale

    def pencil(self,x,re,locked=False,k=1.25,c=.2,I=5.):
        C=self.convection(x);M=la.block_diag(*self.mass)
        h=np.zeros(self.size);h[self.sl[0]]=self.eta
        A=-2/re*np.eye(self.size)-C
        if locked:return A[1:,1:],M[1:,1:],None
        M+=I*np.outer(h,h);A-=c*np.outer(h,h)
        J=np.zeros((self.size+1,self.size+1));J[:-1,:-1]=A
        J[:-1,-1]=-k*h;J[-1,:-1]=h
        B=la.block_diag(M,np.ones((1,1)))
        return J,B,h


def spectrum(A,B,h,shift,nev):
    n=len(A);lu=la.lu_factor(A.astype(complex)-shift*B,check_finite=False)
    op=sla.LinearOperator((n,n),dtype=np.complex128,matvec=lambda v:la.lu_solve(lu,B@v,check_finite=False))
    v,w=sla.eigs(op,k=min(nev,n-2),which='LM',tol=8e-11,ncv=min(n,max(2*nev+8,25)),maxiter=1000,
                 v0=np.random.default_rng(54290).normal(size=n).astype(complex))
    v=shift+1/v;order=np.argsort(abs(v-shift));out=[]
    for i in order:
        e=v[i];q=w[:,i];q/=la.norm(q)
        r=la.norm(A@q-e*(B@q));# relative to Euclidean normalized energy-plus-angle state
        qmass=abs(np.vdot(q,B@q));rec=dict(real=float(e.real),imag=float(e.imag),energy_residual=float(r),mass=float(qmass))
        if h is not None:
            rec.update(rotor_rate=float(abs(h@q[:-1])),angle=float(abs(q[-1])))
        out.append(rec)
    return out


def main(a):
    if a.out.exists():raise RuntimeError('fresh run')
    a.out.mkdir(parents=True);tt=time.perf_counter();x0=coeffs(a.base)
    if a.frozen and a.re!=[77.]:raise ValueError('frozen witness only at Re77')
    f=None if a.frozen else Flow(a.bm,a.bn,max(2*a.bn+24,128))
    if f is not None:
        x=np.zeros((a.bm,a.bn));mm=min(x0.shape[0],a.bm);nn=min(x0.shape[1],a.bn);x[:mm,:nn]=x0[:mm,:nn]
        y=f.coeff_to_white(x)
    odd=Odd(a.m,a.n,max(2*a.n+26,2*(a.bn if not a.frozen else x0.shape[1])+12,128))
    rec=[]
    for re in a.re:
        if f is None:x=x0;hist=[]
        else:y,hist=f.solve(y,re,2e-10,80,25);x=f.from_white(y)
        d=dict(Re=re,base_history=hist,base_projected_residual=None if f is None else float(la.norm(f.residual(y,2/re))))
        for locked in (False,True):
            A,B,h=odd.pencil(x,re,locked)
            z=spectrum(A,B,h,complex(a.shift_real,a.shift_imag),a.nev)
            print('Re',re,'locked',locked,[(i['real'],i['imag']) for i in z],flush=True)
            d['locked' if locked else 'coupled']=z
        rec.append(d)
        (a.out/'partial.json').write_text(json.dumps(rec,indent=2)+'\n',encoding='utf8')
    data=dict(classification='FLOATING_GLOBAL_POLYNOMIAL_GALERKIN_SPECTRUM_NO_CONTINUOUS_INCLUSION',
              base_sha256=hashlib.sha256(a.base.read_bytes()).hexdigest(),M=a.m,N=a.n,base_modes=a.bm,base_radial=a.bn,
              frozen=a.frozen,mean_and_velocity_gram_defect_diagnostic=max(odd.norm_def),cases=rec,
              versions=dict(numpy=np.__version__,scipy=scipy.__version__,python=sys.version.split()[0]),elapsed_seconds=time.perf_counter()-tt)
    (a.out/'status.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--m',type=int,required=True);p.add_argument('--n',type=int,required=True);p.add_argument('--bm',type=int,default=48);p.add_argument('--bn',type=int,default=48)
    p.add_argument('--re',type=float,nargs='+',required=True);p.add_argument('--frozen',action='store_true');p.add_argument('--nev',type=int,default=4)
    p.add_argument('--shift-real',type=float,default=0.);p.add_argument('--shift-imag',type=float,default=.57)
    main(p.parse_args())
