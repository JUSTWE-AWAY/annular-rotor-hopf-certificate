"""Generate an exact dyadic Bernstein path by high-order floating Newton.

Parameter s in [0,1], nu(s)=(1-s)*(2/77)+s*(2/78). The evaluated
path has a globally affine wall lift; each homogeneous coefficient is
a polynomial of degree four, with exact dyadic Bernstein data. No claim
of a residual or equilibrium is made by this generator.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse, hashlib, json, math, sys, time
import numpy as np
import scipy
import scipy.linalg as la
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'round02-continuum'/'numerics'))
from matrixfree_base import Flow

def nu(s):return (1-s)*F(2,77)+s*F(2,78)

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main(a):
    if a.out.exists():raise RuntimeError('fresh output')
    a.out.mkdir(parents=True);t0=time.perf_counter();source=json.loads(a.initial.read_text(encoding='utf8'))
    x0=np.zeros((a.M,a.N));m0,n0=source['M'],source['N'];old=np.array(source['coefficients'],float)/float(1<<source['coefficient_bits'])
    x0[:min(m0,a.M),:min(n0,a.N)]=old[:min(m0,a.M),:min(n0,a.N)]
    f=Flow(a.M,a.N,max(2*a.N+28,128));y=f.coeff_to_white(x0)
    nodes=[F(j,a.degree) for j in range(a.degree+1)];ys=[];xs=[];reports=[]
    for j,s in enumerate(nodes):
        re=2/float(nu(s));y,h=f.solve(y,re,2e-11,120,30);xx=f.from_white(y)
        r=dict(s=str(s),nu=str(nu(s)),Re_display=re,history=h,residual_projected=float(la.norm(f.residual(y,float(nu(s))))),
            displacement_from_frozen=float(la.norm(y-f.coeff_to_white(x0))),successive_displacement=None if not ys else float(la.norm(y-ys[-1])))
        reports.append(r);xs.append(xx.copy());ys.append(y.copy());print('node',j,r['displacement_from_frozen'],r['residual_projected'],flush=True)
    T=np.array([[float(math.comb(a.degree,k)*s**k*(1-s)**(a.degree-k)) for k in range(a.degree+1)] for s in nodes])
    X=la.solve(T,np.array(xs).reshape(len(nodes),-1)).reshape(len(nodes),a.M,a.N)
    D=1<<a.bits;z=[[[int(round(float(c)*D)) for c in row] for row in coeff] for coeff in X]
    d=dict(classification='EXACT_DYADIC_APPROXIMATE_PARAMETER_PATH_NO_RESIDUAL_CLAIM',basis='integrated-legendre-in-physical-r-v1',R=8,interface='5/2',M=a.M,N=a.N,
        degree=a.degree,coefficient_bits=a.bits,bernstein_coefficients=z,viscosity_endpoints=['2/77','1/39'],initial_sha256=digest(a.initial),node_diagnostics=reports,
        versions=dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__),elapsed_seconds=time.perf_counter()-t0)
    (a.out/'path.json').write_text(json.dumps(d,separators=(',',':'))+'\n',encoding='utf8')
    print('saved parameter path',a.out,d['elapsed_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--initial',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--M',type=int,default=160);p.add_argument('--N',type=int,default=96)
    p.add_argument('--degree',type=int,default=4);p.add_argument('--bits',type=int,default=64);a=p.parse_args();assert a.degree==4;main(a)
