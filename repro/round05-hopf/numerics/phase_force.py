"""Direct physical mixed force Gamma=Q(2 Herm L+2 gamma Im A)P."""
from pathlib import Path
from fractions import Fraction as F
import sys,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import series_check,fsum,fprod,frob
from complex_bounds import cf,csum,cscale
from odd_force import base_mix,coeffs
from even_force import coeff
from finite_schur import rational_ball

def source(out,z,geo,dev,s,om,g,odd):
    if odd:
        ids=np.concatenate((z['ids'],geo['ids']));trial=np.concatenate((z['modes'],np.zeros(len(geo['ids']),dtype=np.int32)));sm,sr,sa=(np.concatenate((z[k],geo[k])) for k in ('shape_mid','shape_rad','shape_abs'))
    else:ids=z['ids'];trial=z['modes'];sm,sr,sa=(z[k] for k in ('shape_mid','shape_rad','shape_abs'))
    bm,br,ba=base_mix(z,dev,s);sp=series_check(sm,sr);bp=np.maximum(np.maximum(np.max(absup(bm,br),axis=-1),2.**-100),pm(np.max(br,axis=-1),2.**45));req(np.max(bp)<=2.**31 and np.all(br<=np.ldexp(bp,-45)[...,None]),'checked base mixture scales');rm=geo['r_mid'];rp=float(series_check(rm,geo['r_rad']));ra=float(geo['r_abs'][0]);ob=rational_ball(om);ou=float(pa(abs(ob[0]),ob[1]));req(F.from_float(float(g))==g,'exact dyadic phase');fun=coeffs if odd else coeff
    S,A=fun(out,trial,sm,bm,rm,ob[0]);ss,aa=fun(out,trial,sp,bp,rp,ou,True);es=fsum(fprod(8.,fprod(2.**-37,frob(ss))),fprod(FLOOR,S.size));ea=fsum(fprod(8.,fprod(2.**-37,frob(aa))),fprod(FLOOR,A.size));gs=float(g);p,e=cscale(S.astype(complex),1-1j*gs);q,e1=cscale(A,2j*gs);f,e2=csum(p,q)
    uf=fsum(fsum(fprod(1+gs,es),fprod(2*gs,ea)),fsum(e,fsum(e1,e2)));ss,aa=fun(out,trial,sa,ba,ra,ou,True);ab=pa(pm(1+gs,ss),pm(2*gs,aa));return ids,f,uf,ab
