"""Finite whole high-frequency interval using K(omega)=I+(omega0/omega) Z U*."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys
import numpy as np
import scipy.linalg as la
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from complex_bounds import cf,csum,cscale,cmul,herm,psd,floor_rat
from cert_sine_gram import fsum,fprod
from finite_schur import digest
from mass_balance import matrices

def main(a):
    req(not a.out.exists(),'fresh result');p=json.loads((a.design/'status.json').read_text(encoding='utf8'));req(p['witness_sha256']==digest(a.design/'witness.npz') and p['layout_sha256']==digest(a.layout),'design identity');odd=p['classification']=='VERIFIED_FINITE_ODD_HARMONIC_UNMODIFIED_TEST_CORE';req(odd==a.odd,'parity');s,om=F(p['s']),F(p['omega']);L,M,eps=matrices(a,s);N=L[0].shape[0];req(eps==p['gram_defect_upper'],'Gram agreement')
    with np.load(a.design/'witness.npz',allow_pickle=False) as q:U=q['U'];Z=q['Z']
    un,zn=p['U_upper'],p['Z_upper'];uz=fprod(un,zn)
    def corr(A):
        z,e=cmul(Z.conj().T,A[0]);d,ee=cmul(U,z);er=fsum(fprod(un,e),fsum(ee,fprod(uz,norm_entry(A[1]))));v,e=herm(d);return v,fsum(er,e)
    # Avoid any float representation of the exact imaginary rational: pass a
    # signed rational multiplier to a dedicated wrapper.
    def imag_corr(A,r):
        z,e=cmul(Z.conj().T,A[0]);d,ee=cmul(U,z);er=fsum(fprod(un,e),fsum(ee,fprod(uz,norm_entry(A[1]))));gm=float(r);rr=abs(F.from_float(gm)-r);v,e=cscale(d,1j*gm);er=fsum(fprod(float(up(abs(gm))),er),fsum(e,fprod(float(up(float(rr))),fsum(cf(d),er))));v,e=herm(v);return v,fsum(er,e)
    def addx(A,B):
        x,e=csum(A[0],B[0]);return x,fsum(fsum(A[1],B[1]),e)
    def half(A):
        z,e=cscale(A[0],.5);return z,fsum(fprod(.5,A[1]),e)
    h,e=herm(L[0].astype(complex));h=(h,fsum(e,norm_entry(L[1])));H0=addx(h,imag_corr(M,om));H1=corr(L);mid=addx(H0,half(H1))
    if odd:
        with np.load(a.mass,allow_pickle=False) as q:eta=q['eta']
        H=mm(exact(eta[:,None]),exact(eta[None,:]));H2=imag_corr(H,-F(5,4)/om);end=addx(addx(H0,H1),H2)
    else:end=addx(H0,H1)
    rows=[]
    for label,A in [('t0',H0),('midBernstein',mid),('t1',end)]:
        found=None;lo=None
        for target in (.019,.017,.015,.013,.011,.009,.007,.005,.003,.001):
            try:l,r=psd(A[0],target,A[1]);l=math.nextafter(l/float(pa(1.,eps)),-math.inf)
            except la.LinAlgError:continue
            if l>0:found=(l,r,target);break
        if found:
            l,r,target=found;rows.append({'bernstein':label,'lower':str(floor_rat(l,9)),'target':target,'PSD':r});print(label,l,flush=True)
        else:
            ev=float(la.eigvalsh(A[0],subset_by_index=[0,0],check_finite=False)[0]);rows.append({'bernstein':label,'floating_smallest':ev,'lower':None});print(label,'failed',ev,flush=True)
    ok=all(x['lower'] is not None for x in rows);out={'classification':'VERIFIED_FINITE_BERNSTEIN_CORE_FOR_ALL_HIGH_FREQUENCIES' if ok else 'HIGH_SCALING_FINITE_CORE_GATE_FAILED','odd':odd,'s':str(s),'omega_lower':str(om),'design_sha256':p['witness_sha256'],'rows':rows,'uniform_core_lower':str(min(F(x['lower']) for x in rows)) if ok else None};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('layout','old','old-status','mass','design','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--odd',action='store_true');main(p.parse_args())
