"""Conservative operator error and dyadic complex PSD verification.

The complex arithmetic center is a binary64 pair. Error bounds allow
classical complex products/sums (4 real products per multiplication),
arbitrary summation order and a subnormal allowance. LAPACK factors
are used only as exact dyadic witnesses; PSD is verified by residual.
"""
from pathlib import Path
import sys,math
import numpy as np
import scipy.linalg as la
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import frob,fsum,fprod

def cf(a):
    a=np.asarray(a);req(np.all(np.isfinite(a)),'finite complex array')
    if not np.iscomplexobj(a):return frob(a)
    return sqrt_up(float(pa(pm(frob(a.real),frob(a.real)),pm(frob(a.imag),frob(a.imag)))))

def cmul(a,b):
    a=np.asarray(a);b=np.asarray(b);z=a@b;req(np.all(np.isfinite(z)),'finite complex product')
    k=a.shape[1];e=float(pm(8*gamma(k),pm(cf(a),cf(b))))
    return z,float(pa(e,pm(FLOOR,max(1,8*z.size*k))))

def csum(a,b):
    z=a+b;req(np.all(np.isfinite(z)),'finite complex sum');e=float(pa(pm(2.**-50,pa(cf(a),cf(b))),pm(FLOOR,max(1,4*z.size))))
    return z,e

def cscale(a,s):
    z=a*s;req(np.all(np.isfinite(z)),'finite complex scale');w=math.nextafter(float(abs(s)),math.inf)
    return z,float(pa(pm(2.**-49,pm(cf(a),w)),pm(FLOOR,max(1,4*z.size))))

def herm(a):
    z,e=csum(a,a.conj().T);q,ee=cscale(z,.5);return q,float(pa(pm(.5,e),ee))

def normthin(a,target=None):
    a=np.asarray(a);q,e=cmul(a.conj().T,a);q,ee=herm(q);e=float(pa(e,ee))
    if target is None:
        x=float(la.svdvals(a,check_finite=False)[0]);target=math.nextafter(max(x*x*1.002,1e-14),math.inf)
    n=len(q);H,er=csum(target*np.eye(n),-q);m,rec=psd(H,0.,float(pa(e,er)))
    # H >= -error*I => gram <= target+max(0,-lower(H)).
    ub=sqrt_up(float(pa(target,max(0.,-m))));return ub,{'squared_trial':target,'margin_lower':m,'psd':rec}

def psd(h,target,radius):
    """h+unknown Hermitian op error radius >= returned scalar I."""
    n=h.shape[0];req(n==h.shape[1],'square complex Hermitian')
    hs,e0=herm(h);work,er=csum(hs,-target*np.eye(n));L=la.cholesky(work,lower=True,check_finite=False)
    hh,e=cmul(L,L.conj().T);res,e2=csum(work,-hh)
    total=float(pa(pa(pa(radius,e0),er),pa(pa(e,e2),cf(res))))
    return math.nextafter(target-total,-math.inf),{'op_input_radius':radius,'hermitian_roundoff':e0,'factor_roundoff':e,'factor_residual_frobenius':cf(res),'total_error':total}

def reim_op_radius(re_rad,im_rad):return float(pa(norm_entry(re_rad),norm_entry(im_rad)))

def floor_rat(x,d=10):
    from fractions import Fraction as F
    return F(math.floor(F.from_float(float(x))*10**d),10**d)

def ceil_rat(x,d=10):
    from fractions import Fraction as F
    z=F.from_float(float(x))*10**d;return F(-((-z.numerator)//z.denominator),10**d)
