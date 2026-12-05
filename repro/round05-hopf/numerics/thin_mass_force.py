"""Only the frequency-scaled mass part of Q A* Z; exact matching modes."""
from pathlib import Path
import sys,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import series_check,frob,fsum,fprod
from complex_bounds import cf,cmul
from finite_schur import rational_ball

def source(out,z,geo,omega,raw,rr,ri,odd):
    if odd:
        ids=np.concatenate((z['ids'],geo['ids']));trial=np.concatenate((z['modes'],np.zeros(len(geo['ids']),dtype=np.int32)));sm,sr,sa=(np.concatenate((z[k],geo[k])) for k in ('shape_mid','shape_rad','shape_abs'))
    else:ids=z['ids'];trial=z['modes'];sm,sr,sa=(z[k] for k in ('shape_mid','shape_rad','shape_abs'))
    n=len(ids);sp=series_check(sm,sr);rm=geo['r_mid'];rp=float(series_check(rm,geo['r_rad']));ra=float(geo['r_abs'][0]);ob=rational_ball(omega);ou=float(pa(abs(ob[0]),ob[1]));same=(out[:,None]==trial[None,:]).astype(float)
    # shape raw node convention [trial,component,node]. Only R,T are used.
    A=-1j*ob[0]*same[:,None,None,:]*rm[None,None,:,None]*sm[:,[3,4],:].transpose(1,2,0)[None,:,:,:]
    B=pm(pm(pm(same[:,None,:],ou),rp),sp[:,[3,4]].T[None,:,:]);e0=fsum(fprod(8.,fprod(2.**-37,frob(B))),fprod(FLOOR,A.size));Z=raw[ids];R=rr[ids];I=ri[ids];er=sqrt_up(float(pa(pm(frob(R),frob(R)),pm(frob(I),frob(I)))));X=A.reshape(-1,n);v,e=cmul(X,Z);e=fsum(e,fsum(fprod(e0,fsum(cf(Z),er)),fprod(cf(X),er)));Zabs=pa(pa(abs(Z.real),abs(Z.imag)),pa(R,I));B=pm(pm(pm(same[:,None,:],ou),ra),sa[:,[3,4]].T[None,:,:]);ab=pmat(B.reshape(-1,n),Zabs).reshape(len(out),2,Z.shape[1]);return v.reshape(len(out),2,64,Z.shape[1]),e,ab
