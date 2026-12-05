"""Verify physical coupled mass norm and the finite K correction's mass map."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from complex_bounds import cf,cmul,normthin,ceil_rat
from finite_schur import digest

def main(a):
    req(not a.out.exists(),'fresh output');st=json.loads((a.odd/'status.json').read_text(encoding='utf8'));p=json.loads((a.design/'status.json').read_text(encoding='utf8'));d=json.loads(a.layout.read_text(encoding='utf8'))
    req(st['normalized_sha256']==digest(a.odd/'normalized.npz') and p['witness_sha256']==digest(a.design/'witness.npz'),'source identities')
    with np.load(a.odd/'normalized.npz',allow_pickle=False) as z:M=(z['M'],z['Mr']);eta=z['eta']
    with np.load(a.design/'witness.npz',allow_pickle=False) as z:U=z['U'];Z=z['Z']
    H=mm(exact(eta[:,None]),exact(eta[None,:]));M=plus(M,times(H,exact(5.)));n=len(eta);N=d['dimension'];eps=p['gram_defect_upper'];blocks=[np.arange(m['start'],m['end']) for m in d['modes']]+[np.arange(N,n)]
    ub=[];rec=[]
    for ix in blocks:
        z=(M[0][np.ix_(ix,ix)],M[1][np.ix_(ix,ix)]);c=(z[0]+z[0].T)*.5;w=la.eigvalsh(c,subset_by_index=[len(ix)-1,len(ix)-1],check_finite=False)[0];trial=math.nextafter(w*1.001+1e-8,math.inf)
        l,e=psd_lower(minus(exact(trial*np.eye(len(ix))),z),0.);bound=float(pa(trial,max(0.,-l)));ub.append(bound);rec.append([len(ix),trial,e,bound])
    # Orthogonality of physical angular mass, and only mean structural inertia.
    pMass=float(up(max(ub)/math.nextafter(1-eps,-math.inf)));Mp=ceil_rat(pMass,7);Mtail=F(189231042447617,10**16)
    # Exact full form <= Mp+Mtail by positive mass Cauchy--Schwarz.
    full=Mp+Mtail
    mz,emz=cmul(M[0],Z);rm=norm_entry(M[1]);ez=float(pa(emz,pm(rm,p['Z_upper'])));zNorm,zc=normthin(mz);cross=float(pm(p['U_upper'],pa(zNorm,ez)))
    # Euclidean form Herm(K* M) real/imag component bounds in energy.
    dlow=math.nextafter(1-eps,-math.inf);im=ceil_rat(float(up(cross/dlow)),7);re=ceil_rat(float(up(float(pa(max(ub),cross))/dlow)),7)
    hvec,eh=cmul(Z.conj().T,eta[:,None]);kvec,e1=cmul(U,hvec);kv=eta[:,None]+kvec;err=float(pa(pm(p['U_upper'],eh),pa(e1,pm(2.**-50,pa(cf(eta),cf(kvec))))));hBound=ceil_rat(float(up(float(pm(pa(cf(kv),err),cf(eta)))/dlow)),7)
    out={'classification':'VERIFIED_FINITE_AND_FULL_COUPLED_MASS_FORM_NORMS','mass_P_energy_upper':str(Mp),'mass_tail_upper':str(Mtail),'mass_full_energy_upper':str(full),
       'tested_mass_real_change_energy_upper':str(re),'tested_mass_imag_change_energy_upper':str(im),'tested_trace_form_energy_upper':str(hBound),
       'test_correction_mass_norm_euclidean_upper':cross,'mass_Z_norm_certificate':zc,'mass_blocks':rec,'design_sha256':p['witness_sha256']}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS',Mp,full,re,im,hBound,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--odd',type=Path,required=True);p.add_argument('--layout',type=Path,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
