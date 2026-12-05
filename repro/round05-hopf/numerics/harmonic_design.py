"""Verified finite core test map for the unmodified even harmonic pencil."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from complex_bounds import cf,cmul,csum,herm,psd,normthin,reim_op_radius,floor_rat,ceil_rat
from certify_odd_inverse import verified_K
from finite_schur import digest,rational_ball
from normalize_pencil import get_blocks
from path_rational import nu

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True);s=F(a.s);om=F(a.omega);d=json.loads(a.layout.read_text(encoding='utf8'));N=d['dimension'];oldstat=json.loads(a.old_status.read_text(encoding='utf8'));eps=oldstat['energy_gram_defect_upper'];req(oldstat['normalized_forms_sha256']==digest(a.old),'old forms identity')
    old=np.load(a.old,allow_pickle=False);blocks=get_blocks(d,old);Tmean=None
    if a.odd:
        from odd_design import load
        G,C,M,H,eta,Tmean,st=load(argparse.Namespace(odd=a.mass.parent,dev=a.dev),s);eps=max(eps,st['mean_gram_defect_upper']);blocks.append((np.arange(N,len(eta)),Tmean));N=len(eta)
        R=plus(plus(C,times(G,rational_ball(nu(s)))),times(H,rational_ball(F(1,5))));Im=minus(times(M,rational_ball(om)),times(H,rational_ball(F(5,4)/om)));del H
    else:
        G=(old['G'],old['Gr']);C=(old['C'],old['Cr']);
        with np.load(a.mass,allow_pickle=False) as q:M=(q['M'][:N,:N],q['Mr'][:N,:N])
        for j,f in enumerate(a.dev):
            st=json.loads((f/'status.json').read_text(encoding='utf8'));req(st['deviation_index']==j and st['parity']=='even' and st['normalized_sha256']==digest(f/'normalized.npz'),'even delta identity');w=math.comb(4,j)*s**j*(1-s)**(4-j)
            with np.load(f/'normalized.npz',allow_pickle=False) as z:C=plus(C,times((z['C'],z['Cr']),rational_ball(w)))
        R=plus(C,times(G,rational_ball(nu(s))));Im=times(M,rational_ball(om))
    J=R[0]+1j*Im[0];jr=reim_op_radius(R[1],Im[1]);del R,Im,C,G,M
    H,he=herm(J);e,U=la.eigh(H,subset_by_value=(-10,float(a.margin)+.001),check_finite=False);sel=e<a.margin;U=U[:,sel];e=e[sel];del H
    lu=la.lu_factor(J,check_finite=False);Z=la.lu_solve(lu,U*(a.margin-e),trans=2,check_finite=False);del lu;Un,ur=normthin(U);Zn,zr=normthin(Z);kn,krec=verified_K(U,Z,Un,Zn);Kg=float(pm(kn,sqrt_up(float(up(float(pa(1.,eps))/math.nextafter(1-eps,-math.inf))))))
    coarse=float(pa(1.,pm(Un,Zn)));Q,qe=cmul(Z.conj().T,J);B,be=cmul(U,Q);S,se=csum(J,B);H,he=herm(S);err=float(pa(pm(coarse,jr),pa(pa(pm(Un,qe),be),pa(se,he))));del J,Q,B,S
    found=None
    for z in [.0195,.019,.0185,.018,.017,.016,.015,.012,.008,.004]:
        try:lo,ps=psd(H,z,err);found=(lo,ps);break
        except la.LinAlgError:pass
    req(found is not None,'positive verified finite harmonic core');lo,ps=found;lo=math.nextafter(lo/float(pa(1.,eps)),-math.inf)
    raw=np.zeros_like(Z);rr=np.zeros(Z.shape);ri=np.zeros(Z.shape);tn=0.
    for ids,T in blocks:
        j,k=mm(exact(T),exact(Z[ids].real));l,m=mm(exact(T),exact(Z[ids].imag));raw[ids]=j+1j*l;rr[ids]=k;ri[ids]=m;tn=max(tn,norm_ball(exact(T)))
    f=a.out/'witness.npz';extra={} if Tmean is None else {'Tmean':Tmean};np.savez_compressed(f,U=U,Z=Z,rawZ=raw,rawZ_re_radius=rr,rawZ_im_radius=ri,**extra)
    out={'classification':'VERIFIED_FINITE_ODD_HARMONIC_UNMODIFIED_TEST_CORE' if a.odd else 'VERIFIED_FINITE_EVEN_HARMONIC_UNMODIFIED_TEST_CORE','s':str(s),'omega':str(om),'rank':U.shape[1],'layout_sha256':digest(a.layout),'witness_sha256':digest(f),
       'gram_defect_upper':eps,'core_energy_lower':str(floor_rat(lo,9)),'test_norm_energy_upper':str(ceil_rat(Kg,8)),'U_upper':Un,'Z_upper':Zn,'test_correction_energy_upper':str(ceil_rat(float(pm(pm(Un,Zn),sqrt_up(float(up(float(pa(1.,eps))/math.nextafter(1-eps,-math.inf)))))),8)),
       'raw_transform_norm_gross_upper':tn,'finite_matrix_error':jr,'PSD':ps,'K_certificate':krec,'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS harmonic finite',out['core_energy_lower'],out['test_norm_energy_upper'],out['rank'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--old-status',type=Path,required=True);p.add_argument('--mass',type=Path,required=True);p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--s',default='9/16');p.add_argument('--omega',default='6133/5000');p.add_argument('--margin',type=float,default=.02);p.add_argument('--odd',action='store_true');main(p.parse_args())
