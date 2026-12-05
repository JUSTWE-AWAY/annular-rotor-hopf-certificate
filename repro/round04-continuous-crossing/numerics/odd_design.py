"""Dyadic deflation and shared test-map design for the odd reduced pencil.

At fixed (s, i*omega), add b v* to the physical reduced velocity pencil.
The addition is a proof device, never a change in the physical eigenmodel.
The finite test map is I+Z U*; interval/PSD verification is independent
of the floating eigensolver used to choose its columns.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from complex_bounds import cf,cmul,csum,cscale,herm,psd,normthin,reim_op_radius,floor_rat,ceil_rat
from finite_schur import digest,rational_ball
from normalize_pencil import get_blocks
from path_rational import nu

def load(a,s):
    st=json.loads((a.odd/'status.json').read_text(encoding='utf8'));req(st['normalized_sha256']==digest(a.odd/'normalized.npz'),'odd anchor identity')
    with np.load(a.odd/'normalized.npz',allow_pickle=False) as z:
        G=(z['G'],z['Gr']);C=(z['C'],z['Cr']);M=(z['M'],z['Mr']);eta=z['eta'];Tmean=z['Tmean']
    for j in range(5):
        p=a.dev[j];d=json.loads((p/'status.json').read_text(encoding='utf8'));req(d['normalized_sha256']==digest(p/'normalized.npz') and d['deviation_index']==j and d['parity']=='odd' and d['layout_sha256']==st['layout_sha256'],'deviation anchor')
        w=math.comb(4,j)*s**j*(1-s)**(4-j)
        with np.load(p/'normalized.npz',allow_pickle=False) as z:C=plus(C,times((z['C'],z['Cr']),rational_ball(w)))
    H=mm(exact(eta[:,None]),exact(eta[None,:]));M=plus(M,times(H,exact(5.)))
    return G,C,M,H,eta,Tmean,st

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True);s=F(a.s);om=F(a.omega)
    G,C,M,H,eta,Tmean,st=load(a,s);N=len(eta);eps0=json.loads(a.old_status.read_text(encoding='utf8'))['energy_gram_defect_upper'];eps=max(eps0,st['mean_gram_defect_upper']);req(eps<1e-5,'Gram identity')
    # Exact reduced pencil at nonzero imaginary lambda. Structural H includes
    # only the wall trace. The inertia belongs to the physical mass.
    R=plus(plus(C,times(G,rational_ball(nu(s)))),times(H,rational_ball(F(1,5))))
    Im=minus(times(M,rational_ball(om)),times(H,rational_ball(F(5,4)/om)))
    J=R[0]+1j*Im[0];jr=reim_op_radius(R[1],Im[1]);print('pencil dimension',N,'entry operator error',jr,flush=True)
    del R,Im,C,G,H
    lu=la.lu_factor(J,check_finite=False);rng=np.random.default_rng(615328);y=rng.normal(size=N)+1j*rng.normal(size=N);y/=la.norm(y)
    for _ in range(12):
        x=la.lu_solve(lu,y,check_finite=False);x/=la.norm(x);y=la.lu_solve(lu,x,trans=2,check_finite=False);y/=la.norm(y)
    x=la.lu_solve(lu,y,check_finite=False);sig=1/la.norm(x);x/=la.norm(x);y=J@x;y/=la.norm(y);del lu
    alpha=float(F(a.alpha));b=alpha*y;v=x
    # b and v are exact dyadic arrays as stored. No approximate rank-one
    # norm or singular value is taken as exact evidence.
    D,de=cmul(b[:,None],v.conj()[None,:]);S,se=csum(J,D);sr=float(pa(jr,pa(de,se)));del D,J
    H0,he=herm(S);eig,U=la.eigh(H0,subset_by_value=(-10,float(a.margin)+.001),check_finite=False);sel=eig<float(a.margin);U=U[:,sel];eig=eig[sel];del H0
    rank=U.shape[1];req(0<rank<100,'small useful correction rank');lu=la.lu_factor(S,check_finite=False)
    Z=la.lu_solve(lu,U*(float(a.margin)-eig),trans=2,check_finite=False)
    # Auxiliary primal and adjoint responses, for a later correlated scalar
    # characteristic enclosure. These are witnesses only at this stage.
    xh=la.lu_solve(lu,b,check_finite=False);zh=la.lu_solve(lu,v,trans=2,check_finite=False)
    residual_x=float(la.norm(b-S@xh));residual_z=float(la.norm(v-S.conj().T@zh));chi=1-np.vdot(v,xh);del lu
    un,urec=normthin(U);zn,zrec=normthin(Z);kd=float(pm(un,zn));kn=float(pa(1.,kd))
    # Use the exact dyadic low-rank map K=I+Z U* and the interval S.
    Q,qe=cmul(Z.conj().T,S);D,de=cmul(U,Q);Jj,je=csum(S,D);H1,he=herm(Jj)
    rad=float(pa(pm(kn,sr),pa(pa(pm(un,qe),de),pa(je,he))))
    del Q,D,Jj,S
    trials=[];lo=None
    for target in [.0195,.019,.0185,.018,.017,.016,.014,.01,.005]:
        if target>=float(a.margin):continue
        try:l,rec=psd(H1,target,rad);lo=(l,rec,target);trials.append([target,l]);break
        except la.LinAlgError:trials.append([target,'Cholesky witness failed'])
    req(lo is not None,'positive finite deflated tested operator');l,rec,target=lo
    Gupper=float(pa(1.,eps));Glower=math.nextafter(1-eps,-math.inf);kenergy=float(pm(kn,sqrt_up(float(up(Gupper/Glower)))));core=math.nextafter(l/Gupper,-math.inf);req(core>0,'positive finite core energy')
    d=json.loads(a.layout.read_text(encoding='utf8'));old=np.load(a.old,allow_pickle=False);blocks=get_blocks(d,old);blocks.append((np.arange(d['dimension'],N),Tmean))
    raw=np.zeros_like(Z);rr=np.zeros(Z.shape);ri=np.zeros(Z.shape);tbound=0.
    for ids,T in blocks:
        q1,q1r=mm(exact(T),exact(Z[ids].real));q2,q2r=mm(exact(T),exact(Z[ids].imag));raw[ids]=q1+1j*q2;rr[ids]=q1r;ri[ids]=q2r;tbound=max(tbound,norm_ball(exact(T)))
    dest=a.out/'witness.npz';np.savez_compressed(dest,U=U,Z=Z,b=b,v=v,rawZ=raw,rawZ_re_radius=rr,rawZ_im_radius=ri,xh=xh,zh=zh,Tmean=Tmean)
    out={'classification':'VERIFIED_FINITE_DEFLECTED_ODD_TEST_MAP_NOT_CONTINUOUS_INVERSE_OR_EIGENVALUE','s':str(s),'nu':str(nu(s)),'omega':str(om),'alpha_witness':a.alpha,'rank':rank,
       'finite_pencil_interval_operator_error':jr,'deflected_operator_interval_error':sr,'gram_defect_upper':eps,'core_energy_lower':str(floor_rat(core,9)),
       'core_energy_display':core,'test_map_norm_upper':str(ceil_rat(kenergy,9)),'test_map_euclidean_upper':kn,'test_correction_euclidean_upper':kd,'U_upper':un,'Z_upper':zn,
       'U_cert':urec,'Z_cert':zrec,'finite_psd':rec,'trials':trials,'raw_transform_norm_gross_upper':tbound,'witness_sha256':digest(dest),
       'floating_smallest_singular_display':float(sig),'floating_deflated_chi_display':[float(chi.real),float(chi.imag)],'floating_primal_residual':residual_x,'floating_adjoint_residual':residual_z,
       'floating_response_norms':[float(la.norm(xh)),float(la.norm(zh))],'layout_sha256':digest(a.layout),'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS finite odd core',out['core_energy_lower'],out['test_map_norm_upper'],'rank',rank,'chi',out['floating_deflated_chi_display'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--old-status',type=Path,required=True)
    p.add_argument('--odd',type=Path,required=True);p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--s',default='9/16');p.add_argument('--omega',default='6133/10000');p.add_argument('--alpha',default='3/100');p.add_argument('--margin',type=float,default=.02);main(p.parse_args())
