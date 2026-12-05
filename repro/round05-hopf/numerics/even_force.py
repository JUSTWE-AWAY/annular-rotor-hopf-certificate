"""Even nonzero-mode symmetric/adjoint force including imaginary mass."""
from pathlib import Path
import sys,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import series_check,frob,fsum,fprod
from complex_bounds import cf,cmul
from finite_schur import rational_ball
from odd_force import base_mix

def coeff(out,trial,S,B,r,om,major=False):
    m=out[:,None];n=trial[None,:];q=S.ndim==3;nn=n[...,None] if q else n
    R,T,Rt,Tt=(S[None,:,i] for i in (3,4,5,6));shape=(len(out),len(trial))+( (S.shape[-1],) if q else () );sr,st,ar,at=(np.zeros(shape) for _ in range(4));MB=len(B)
    def ex(x):return x[...,None] if q else x
    def ad(a,b):return pa(a,b) if major else a+b
    def pr(a,b):return pm(a,b) if major else a*b
    def ad3(a,b,c):return ad(ad(a,b),c)
    def ad4(a,b,c,d):return ad(ad(a,b),ad(c,d))
    for k0 in (abs(m-n),m+n):
        ok=(k0>=1)&(k0<=MB);k=np.where(ok,k0,1);K=ex(k);u,v,ut,vt=(B[k-1,i] for i in range(4));sm=((m==k+n)&ok).astype(float);dm=((m==abs(k-n))&(k!=n)&ok).astype(float)
        co=(sm+dm,dm-sm,sm+np.where(n>k,1,-1)*dm,sm+np.where(k>n,1,-1)*dm);cc,ss,cs,sc=(ex(abs(x) if major else x) for x in co)
        if major:
            Q=pr(.5,ad3(vt,pr(K,u),v));sr=ad(sr,ad(pr(pr(cc,ut),R),pr(pr(ss,Q),T)));st=ad(st,ad(pr(pr(sc,Q),R),pr(pr(cs,ut),T)))
            ar=ad(ar,pr(.5,ad3(pr(pr(cc,u),Rt),pr(ad(pr(pr(ss,nn),v),pr(cc,ut)),R),pr(pr(ss,ad(v,vt)),T))))
            at=ad(at,pr(.5,ad3(pr(pr(cs,u),Tt),pr(ad(pr(pr(sc,nn),v),pr(cs,ad(pr(K,v),u))),T),pr(pr(sc,ad(pr(K,u),pr(2.,v))),R))))
        else:
            Q=.5*(vt-K*u-v);sr+=cc*ut*R+ss*Q*T;st+=sc*Q*R-cs*ut*T
            ar+=.5*(-cc*u*Rt+(ss*nn*v+cc*ut)*R+ss*(v+vt)*T)
            at+=.5*(-cs*u*Tt+(-sc*nn*v+cs*(K*v+u))*T+sc*(-K*u-2*v)*R)
    same=ex((m==n).astype(float));w=pr(float(om),r) if major else float(om)*r
    if major:ar=ad(ar,pr(same,pr(w,R)));at=ad(at,pr(same,pr(w,T)))
    else:ar=ar-1j*same*w*R;at=at-1j*same*w*T
    if q:return np.stack((sr.transpose(0,2,1),st.transpose(0,2,1)),axis=1),np.stack((ar.transpose(0,2,1),at.transpose(0,2,1)),axis=1)
    return np.stack((sr,st),axis=1),np.stack((ar,at),axis=1)

def source(out,z,geo,dev,s,om,raw,rr,ri):
    ids=z['ids'];trial=z['modes'];sm,sr,sa=(z[k] for k in ('shape_mid','shape_rad','shape_abs'));bm,br,ba=base_mix(z,dev,s);sp=series_check(sm,sr)
    bp=np.maximum(np.maximum(np.max(absup(bm,br),axis=-1),2.**-100),pm(np.max(br,axis=-1),2.**45));req(np.max(bp)<=2.**31 and np.all(br<=np.ldexp(bp,-45)[...,None]),'checked base mixture scales')
    rm=geo['r_mid'];rp=float(series_check(rm,geo['r_rad']));ra=float(geo['r_abs'][0]);ob=rational_ball(om);ou=float(pa(abs(ob[0]),ob[1]));a,b=coeff(out,trial,sm,bm,rm,ob[0]);aa,bb=coeff(out,trial,sp,bp,rp,ou,True)
    n=len(ids);es=fsum(fprod(8.,fprod(2.**-37,frob(aa))),fprod(FLOOR,a.size));ea=fsum(fprod(8.,fprod(2.**-37,frob(bb))),fprod(FLOOR,b.size));Z=raw[ids];R=rr[ids];I=ri[ids];er=sqrt_up(float(pa(pm(frob(R),frob(R)),pm(frob(I),frob(I)))))
    b2=b.reshape(-1,n);v,e=cmul(b2,Z);e=fsum(e,fsum(fprod(ea,fsum(cf(Z),er)),fprod(cf(b2),er)));v=v.reshape(len(out),2,64,Z.shape[1]);f=np.concatenate((a.astype(complex),v),axis=-1)
    aa,bb=coeff(out,trial,sa,ba,ra,ou,True);Zabs=pa(pa(abs(Z.real),abs(Z.imag)),pa(R,I));b=pmat(bb.reshape(-1,n),Zabs).reshape(len(out),2,Z.shape[1]);return ids,f,fsum(es,e),np.concatenate((aa,b),axis=-1)
