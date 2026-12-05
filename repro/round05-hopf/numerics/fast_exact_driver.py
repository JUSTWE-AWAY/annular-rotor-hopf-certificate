"""Alternative exact FLINT arithmetic backend for the existing analytic verifier.

No floating change to the proof: packed integer polynomial multiplication,
Laurent rational moments, and scalar adjoint enclosures are the same
identities. The only enclosure change is safe outward rounding of every
nonnegative modal square to a common decimal denominator before summing.
The independent frozen Python-int/Fraction routines remain available.
"""
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
import sys,math,time,runpy
from flint import fmpz,fmpq,fmpz_poly

ROOT=Path(__file__).resolve().parents[2]
for p in (ROOT/'round05-hopf'/'numerics',ROOT/'round04-continuous-crossing'/'numerics',ROOT/'round02-continuum'/'numerics',ROOT/'round03-inverse'/'inputs'):
    sys.path.insert(0,str(p))
import verify_base_residual as frozen

old_pack=frozen.pack_signed;old_unpack=frozen.unpack_signed;old_conv=frozen.conv
old_dc=frozen.dict_conv;old_int=frozen.integral_poly;old_norm=frozen.norm_for_mode
def fq(x):return fmpq(x.numerator,x.denominator) if isinstance(x,F) else fmpq(x)
def pf(x):return F(int(x.numerator),int(x.denominator))
def pack(a,w):return fmpz(old_pack(a,w))
def unpack(z,w,length):return old_unpack(int(z),w,length)

def conv(a,b):
    if all(type(v) is int for v in a) and all(type(v) is int for v in b) and min(len(a),len(b))>3:
        n=len(a)+len(b)-1;z=(fmpz_poly(a)*fmpz_poly(b)).coeffs();return [int(v) for v in z]+[0]*(n-len(z))
    return old_conv(a,b)

def dc(a,b):
    a={k:v for k,v in a.items() if v};b={k:v for k,v in b.items() if v};
    if not a or not b:return {}
    lo,hi=min(a),max(a);l,h=min(b),max(b)
    # Decline a dense allocation for unexpectedly large sparse exponents.
    if max(hi-lo,h-l)>4096:return old_dc(a,b)
    da=math.lcm(*(v.denominator if isinstance(v,F) else 1 for v in a.values()));db=math.lcm(*(v.denominator if isinstance(v,F) else 1 for v in b.values()));A=[0]*(hi-lo+1);B=[0]*(h-l+1)
    for i,v in a.items():A[i-lo]=int(v*da)
    for i,v in b.items():B[i-l]=int(v*db)
    z=(fmpz_poly(A)*fmpz_poly(B)).coeffs();D=da*db
    return {j+lo+l:(int(x) if D==1 else F(int(x),D)) for j,x in enumerate(z) if x}

@lru_cache(None)
def moment(j,k):return tuple(fq(v) for v in frozen.moment(j,k))
def ip(a,k=0):
    out=[fmpq(0) for j in range(4)]
    for j,c in a.items():
        if c:
            x=fq(c)
            for i,v in enumerate(moment(j,k)):out[i]+=x*v
    return [pf(x) for x in out]

def nrm(m,c,D,lo,hi):
    a,b,w=old_norm(m,c,D,lo,hi);p=max(F(0),-frozen.ceil_frac(-a,45));q=frozen.ceil_frac(b,45);return p,q,frozen.ceil_frac(max(w,q-p),45)

def check():
    # Compare against frozen Python arithmetic before installing hooks.
    a={-7:F(3,17),-2:-4,9:7,12:0};b={-1:-4,2:F(5,8),7:2};normalize=lambda z:{k:v for k,v in z.items() if v}
    assert normalize(dc(a,b))==normalize(old_dc(a,b))
    for k in range(3):assert ip(a,k)==old_int(a,k)
    assert unpack(pack([4,-11,0,-19,2],40),40,5)==[4,-11,0,-19,2]
    assert conv(list(range(-4,12)),[(-1)**j*j for j in range(15)])==old_conv(list(range(-4,12)),[(-1)**j*j for j in range(15)])
    lo,hi=frozen.log8_interval(300);xs=[]
    for m in (1,2,5,16):
        c=[j*j-9*j+((-1)**j)*7 for j in range(21)];xs.append((m,c,old_norm(m,c,71,lo,hi)))
    frozen.pack_signed=pack;frozen.unpack_signed=unpack;frozen.conv=conv;frozen.dict_conv=dc;frozen.integral_poly=ip;frozen.norm_for_mode=nrm
    for m,c,(x,y,w) in xs:
        a,b,z=old_norm(m,c,71,lo,hi);assert (a,b,z)==(x,y,w)
        l,h,z=nrm(m,c,71,lo,hi);assert l<=x<=y<=h
    print('FLINT exact arithmetic against frozen Python fixtures: PASS',flush=True)

if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        q=Path(sys.argv[1]).resolve();assert q.parent in (ROOT/'round04-continuous-crossing'/'numerics',ROOT/'round05-hopf'/'numerics');sys.argv=sys.argv[1:];runpy.run_path(str(q),run_name='__main__')
