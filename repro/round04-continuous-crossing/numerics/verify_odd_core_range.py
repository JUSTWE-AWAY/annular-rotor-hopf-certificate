"""Uniform finite odd tested coercivities at viscosity Bernstein coefficients."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from complex_bounds import cf,cmul,csum,herm,psd,normthin,reim_op_radius,floor_rat,ceil_rat
from finite_schur import digest,rational_ball
from path_rational import nu

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True);st=json.loads((a.odd/'status.json').read_text(encoding='utf8'));p=json.loads((a.design/'status.json').read_text(encoding='utf8'));dv=json.loads((a.dev/'status.json').read_text(encoding='utf8'))
    req(st['normalized_sha256']==digest(a.odd/'normalized.npz') and dv['normalized_sha256']==digest(a.dev/'normalized.npz') and p['witness_sha256']==digest(a.design/'witness.npz'),'matrix/witness identity')
    j=dv['deviation_index'];s=F(j,4);om=F(p['omega'])
    with np.load(a.odd/'normalized.npz',allow_pickle=False) as z,np.load(a.dev/'normalized.npz',allow_pickle=False) as w:
        G=(z['G'],z['Gr']);C=plus((z['C'],z['Cr']),(w['C'],w['Cr']));M=(z['M'],z['Mr']);eta=z['eta']
    with np.load(a.design/'witness.npz',allow_pickle=False) as w:U=w['U'];Z=w['Z'];b=w['b'];v=w['v']
    H=mm(exact(eta[:,None]),exact(eta[None,:]));M=plus(M,times(H,exact(5.)))
    R=plus(plus(C,times(G,rational_ball(nu(s)))),times(H,rational_ball(F(1,5))));Im=minus(times(M,rational_ball(om)),times(H,rational_ball(F(5,4)/om)))
    J=R[0]+1j*Im[0];jr=reim_op_radius(R[1],Im[1]);del R,Im,C,G
    D,de=cmul(b[:,None],v.conj()[None,:]);S,se=csum(J,D);sr=float(pa(jr,pa(de,se)));del D,J
    Un=p['U_upper'];Zn=p['Z_upper'];Kn=p['test_map_euclidean_upper'];Q,qe=cmul(Z.conj().T,S);D,de=cmul(U,Q);A,ae=csum(S,D);H1,he=herm(A)
    er=float(pa(pm(Kn,sr),pa(pa(pm(Un,qe),de),pa(ae,he))));del S,Q,D,A
    val=None;tr=[]
    for target in [.0195,.019,.0185,.018,.017,.016,.015,.012,.009,.005]:
        try:l,rec=psd(H1,target,er);val=(l,rec);tr.append([target,l]);break
        except la.LinAlgError:tr.append([target,'Cholesky witness failed'])
    req(val is not None,'positive finite odd core for Bernstein coefficient');l,rec=val;eps=p['gram_defect_upper'];lE=math.nextafter(l/float(pa(1.,eps)),-math.inf);req(lE>0,'energy positivity')
    out={'classification':'VERIFIED_FINITE_ODD_STABILIZED_TEST_CORE_BERNSTEIN_COEFFICIENT','j':j,'s':str(s),'omega':str(om),'core_energy_lower':str(floor_rat(lE,9)),
       'design_sha256':p['witness_sha256'],'normalized_delta_sha256':dv['normalized_sha256'],'trials':tr,'PSD':rec,'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out['j'],out['core_energy_lower'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--odd',type=Path,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--dev',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
