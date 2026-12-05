"""Odd dimensionless force amplitudes for the shared spectral tail test.

Physical perturbations are (R sin(n phi), -T cos(n phi)); n=0 is
independent mean swirl with R=0. Output (a,b) uses that same convention.
The full pencil is tested at lambda=i*omega; its mass cancels in S+S*,
and the adjoint correction includes -i*omega*r times the velocity.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import series_check,fsum,fprod,frob
from complex_bounds import cf,cmul
from finite_schur import rational_ball

def base_mix(z,devs,s):
    q=64;M=160;mid=np.zeros((M,4,q));rad=np.zeros_like(mid);ab=np.zeros((M,4))
    n=len(z['base_mid']);mid[:n]=z['base_mid'];rad[:n]=z['base_rad'];ab[:n]=z['base_abs']
    for j,p in enumerate(devs):
        w=math.comb(4,j)*s**j*(1-s)**(4-j);wb=rational_ball(w)
        with np.load(p,allow_pickle=False) as v:
            mid,rad=plus((mid,rad),times((v['base_mid'],v['base_rad']),wb));ab=pa(ab,pm(v['base_abs'],float(pa(abs(wb[0]),wb[1]))))
    return mid,rad,ab

def coeffs(out,trial,S,B,r,omega,majorant=False):
    """Return (symmetric, adjoint) arrays [out,trial,component,node].

    For majorant=True arrays have no node dimension; all arithmetic in
    the explicit nonnegative monomial sum is rounded upward.
    """
    nn=trial[None,:];mm=out[:,None];nq=S.ndim==3
    ex=(...,None) if nq else (...,)
    R=S[None,:,3];T=S[None,:,4];Rt=S[None,:,5];Tt=S[None,:,6]
    N=nn[...,None] if nq else nn;shape=(len(out),len(trial))+( (S.shape[-1],) if nq else () )
    sr,st,ar,at=(np.zeros(shape) for _ in range(4));M=len(B)
    def adj(a,b):return pa(a,b) if majorant else a+b
    def prod(a,b):return pm(a,b) if majorant else a*b
    def sign(a):return abs(a) if majorant else a
    def sum3(a,b,c):return adj(adj(a,b),c)
    def sum4(a,b,c,d):return adj(adj(a,b),adj(c,d))
    def exp(x):return x[...,None] if nq else x
    for k0 in (abs(mm-nn),mm+nn):
        ok=(k0>=1)&(k0<=M)&(mm>0)&(nn>0);k=np.where(ok,k0,1)
        u,v,ut,vt=(B[k-1,j] for j in range(4));K=exp(k)
        sm=((mm==k+nn)&ok).astype(float);dm=((mm==abs(k-nn))&(k!=nn)&ok).astype(float)
        cc,ss,cs,sc=(exp(sign(w)) for w in (sm+dm,dm-sm,sm+np.where(nn>k,1,-1)*dm,sm+np.where(k>nn,1,-1)*dm))
        if majorant:
            Q=prod(.5,sum3(vt,prod(K,u),v));sr=adj(sr,adj(prod(prod(cs,ut),R),prod(prod(sc,Q),T)))
            st=adj(st,adj(prod(prod(ss,Q),R),prod(prod(cc,ut),T)))
            ar=adj(ar,prod(.5,sum4(prod(prod(cs,u),Rt),prod(prod(cs,ut),R),prod(prod(sc,prod(N,v)),R),prod(prod(sc,adj(v,vt)),T))))
            at=adj(at,prod(.5,sum4(prod(prod(cc,u),Tt),prod(prod(cc,adj(prod(K,v),u)),T),prod(prod(ss,prod(N,v)),T),prod(prod(ss,adj(prod(K,u),prod(2.,v))),R))))
        else:
            Q=.5*(vt-K*u-v);sr+=cs*ut*R-sc*Q*T;st+=-ss*Q*R-cc*ut*T
            ar+=.5*(cs*(-u*Rt+ut*R)-sc*(N*v*R+(v+vt)*T))
            at+=.5*(-cc*u*Tt+cc*(K*v+u)*T+ss*(N*v*T+(K*u+2*v)*R))
    # Mean trial n=0, output m=k. Mean test m=0, input n=k.
    k0=abs(mm-nn);valid=(k0>=1)&(k0<=M);k=np.where(valid,k0,1);K=exp(k)
    u,v,ut,vt=(B[k-1,j] for j in range(4));left=exp((valid&(nn==0)&(mm>0)).astype(float));right=exp((valid&(mm==0)&(nn>0)).astype(float))
    if majorant:
        Q=prod(.5,sum3(vt,prod(K,u),v));sr=adj(sr,prod(left,prod(prod(2.,Q),T)));st=adj(st,adj(prod(left,prod(prod(2.,ut),T)),prod(right,adj(prod(Q,R),prod(ut,T)))))
        ar=adj(ar,prod(left,prod(adj(v,vt),T)))
        at=adj(at,adj(prod(left,adj(prod(u,Tt),prod(adj(prod(K,v),u),T))),prod(prod(.5,right),sum3(prod(u,Tt),prod(adj(prod(2.,prod(K,v)),u),T),prod(adj(prod(K,u),prod(2.,v)),R)))))
    else:
        Q=.5*(vt-K*u-v);sr+=left*(-2*Q*T);st+=left*(-2*ut*T)+right*(-Q*R-ut*T)
        ar+=left*(-(v+vt)*T)
        at+=left*(-u*Tt+(K*v+u)*T)+.5*right*(-u*Tt+(2*K*v+u)*T+(K*u+2*v)*R)
    same=exp((mm==nn).astype(float));rm=prod(float(omega),r) if majorant else float(omega)*r
    if majorant:
        ar=adj(ar,prod(same,prod(rm,R)));at=adj(at,prod(same,prod(rm,T)))
    else:
        ar=ar-1j*same*rm*R;at=at-1j*same*rm*T
    if nq:return np.stack((sr.transpose(0,2,1),st.transpose(0,2,1)),axis=1),np.stack((ar.transpose(0,2,1),at.transpose(0,2,1)),axis=1)
    return np.stack((sr,st),axis=1),np.stack((ar,at),axis=1)

def source(out,z,geo,devs,s,omega,raw,raw_re_rad,raw_im_rad):
    ids=np.concatenate((z['ids'],geo['ids']));trial=np.concatenate((z['modes'],np.zeros(len(geo['ids']),dtype=np.int32)))
    sm,sr,sa=(np.concatenate((z[k],geo[k])) for k in ('shape_mid','shape_rad','shape_abs'))
    bm,br,ba=base_mix(z,devs,s);sp=series_check(sm,sr)
    # The sum of separately enclosed Bernstein coefficients can cancel
    # almost exactly in a very small angular coefficient. Enlarge the
    # monomial scale rather than assuming relative accuracy of the sum.
    bp=np.maximum(np.maximum(np.max(absup(bm,br),axis=-1),2.**-100),pm(np.max(br,axis=-1),2.**45))
    req(np.max(bp)<=2.**31 and np.all(br<=np.ldexp(bp,-45)[...,None]),'enlarged checked base series scales')
    rmid=geo['r_mid'];rrad=geo['r_rad'];rp=series_check(rmid,rrad);rw=float(rp);ra=float(geo['r_abs'][0]);wb=rational_ball(omega);wu=float(pa(abs(wb[0]),wb[1]))
    sm0,am=coeffs(out,trial,sm,bm,rmid,wb[0]);sabs,aabs=coeffs(out,trial,sp,bp,rw,wu,True)
    # Safe sum of monomial errors, including the mass radius and complex
    # scalar rounding, after checking each input node relative radius.
    q=64;zeta=2.**-37;es=fprod(sqrt_up(q),fprod(zeta,frob(sabs)));ea=fprod(sqrt_up(q),fprod(zeta,frob(aabs)))
    es=fsum(es,fprod(FLOOR,sm0.size));ea=fsum(ea,fprod(FLOOR,am.size));n=len(ids)
    Z=raw[ids];Zr=raw_re_rad[ids];Zi=raw_im_rad[ids];ez0=sqrt_up(float(pa(pm(frob(Zr),frob(Zr)),pm(frob(Zi),frob(Zi)))))
    am2=am.reshape(-1,n);fm,e=cmul(am2,Z);ez=fsum(fsum(fprod(ea,fsum(cf(Z),ez0)),fprod(cf(am2),ez0)),e)
    fm=fm.reshape(len(out),2,q,Z.shape[1]);f=np.concatenate((sm0.astype(np.complex128),fm),axis=-1)
    sab,aab=coeffs(out,trial,sa,ba,ra,wu,True)
    Zabs=pa(pa(abs(Z.real),abs(Z.imag)),pa(Zr,Zi));Zb=pmat(aab.reshape(-1,n),Zabs).reshape(len(out),2,Z.shape[1]);ab=np.concatenate((sab,Zb),axis=-1)
    return ids,f,fsum(es,ez),ab
