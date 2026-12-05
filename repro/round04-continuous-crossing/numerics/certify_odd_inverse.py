"""Integrate complex odd mixed Gram shards and certify a rank-one resolvent.

The result refers to S=A(i omega;U_h,nu)+b v*, not to the physical A.
Removing the rank term requires the independent scalar characteristic
equation. Neither invertibility of S nor a finite pencil root proves that
scalar equation has a zero.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import fsum,fprod,frob
from complex_bounds import cf,cmul,csum,herm,psd,normthin,floor_rat,ceil_rat
from finite_schur import digest
from normalize_pencil import get_blocks
from path_rational import nu

def acc2(xs):
    q=0.
    for x in xs:q=fsum(q,fprod(x,x))
    return sqrt_up(q)

def collect(a,dim,pst):
    G=np.zeros((dim,dim),complex);cover=set();rows=0;eg=eh=em2=0.;rec=[]
    for f in a.shards:
        s=json.loads((f/'status.json').read_text(encoding='utf8'));req(s['classification']=='VALIDATED_COMPLEX_AUGMENTED_ODD_CONTINUOUS_MIXED_GRAM_SHARD' and s['design_sha256']==pst['witness_sha256'] and s['augmented_dimension']==dim,'same complex Gram witness')
        l,r=s['angular_range'];part=set(range(l,r));req(not part.intersection(cover),'disjoint ranges');cover|=part;rows+=s['rows']
        q=f/'gram-center.npz';req(digest(q)==s['center_gram_sha256'],'complex Gram SHA256')
        with np.load(q,allow_pickle=False) as z:G,e=csum(G,z['G'])
        eg=fsum(eg,fsum(e,s['gram_roundoff_operator_upper']));eh=fsum(eh,s['high_analytic_quadratic_error_upper']);em2=fsum(em2,fsum(fprod(s['low_map_error_upper'],s['low_map_error_upper']),fprod(s['high_map_error_upper'],s['high_map_error_upper'])))
        rec.append({'range':[l,r],'rows':s['rows'],'status_sha256':digest(f/'status.json'),'gram_sha256':s['center_gram_sha256']})
    req(cover==set(range(433)) and rows==43444,'complete output angular range and all low sine rows')
    return G,eg,eh,sqrt_up(em2),rec

def transform(G,U,blocks,Tn,Un):
    N=U.shape[0];rank=U.shape[1];A=G[:N,:N].copy();b=G[:N,N:].copy();c=G[N:,:N].copy();q=G[N:,N:].copy()
    Er=[];Eb=[];Ec=[];Ecc=[]
    for ids,T in blocks:
        A[ids],e=cmul(T.T,A[ids]);Er.append(e)
        b[ids],e=cmul(T.T,b[ids]);Eb.append(e)
    for ids,T in blocks:
        A[:,ids],e=cmul(A[:,ids],T);Ec.append(e)
        c[:,ids],e=cmul(c[:,ids],T);Ecc.append(e)
    e0=fsum(fprod(acc2(Er),Tn),acc2(Ec));e1=acc2(Eb);e2=acc2(Ecc)
    m,e=cmul(b,U.conj().T);A,ee=csum(A,m);e0=fsum(e0,fsum(fprod(e1,Un),fsum(e,ee)));del m,b
    m,e=cmul(U,c);A,ee=csum(A,m);e0=fsum(e0,fsum(fprod(e2,Un),fsum(e,ee)));del m,c
    m,e=cmul(U,q);n,ee=cmul(m,U.conj().T);A,eee=csum(A,n);e0=fsum(e0,fsum(fprod(e,Un),fsum(ee,eee)));del m,n,q
    A,e=herm(A);return A,fsum(e0,e)

def verified_K(U,Z,Un,Zn):
    W=np.column_stack((U,Z));Q,R=la.qr(W,mode='economic',check_finite=False);p,e=cmul(Q,R);res,ee=csum(W,-p);ew=fsum(cf(res),fsum(e,ee));h,e=cmul(Q.conj().T,Q);q,ee=csum(h,-np.eye(h.shape[0]));eq=fsum(cf(q),fsum(e,ee));req(eq<1,'near isometry of QR witness')
    r=U.shape[1];RU=R[:,:r];RZ=R[:,r:];eu=fsum(ew,fprod(eq,cf(RU)));ez=fsum(ew,fprod(eq,cf(RZ)))
    h,e=cmul(RZ,RU.conj().T);h,ee=csum(np.eye(h.shape[0]),h);en=fsum(e,ee);hn,rec=normthin(h)
    kn=fsum(max(1.,fsum(hn,en)),fsum(fprod(ez,Un),fprod(fsum(Zn,ez),eu)))
    return kn,{'W_QR_residual':ew,'Q_gram_defect':eq,'U_error_to_orthonormal_coordinates':eu,'Z_error_to_orthonormal_coordinates':ez,'small_K_norm':hn,'small_norm_certificate':rec,'K_euclidean_upper':kn}

def main(a):
    start=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True);d=json.loads(a.layout.read_text(encoding='utf8'));p=json.loads((a.design/'status.json').read_text(encoding='utf8'))
    req(digest(a.design/'witness.npz')==p['witness_sha256'],'test map identity')
    with np.load(a.design/'witness.npz',allow_pickle=False) as w:U=w['U'];Z=w['Z'];Tm=w['Tmean']
    N,rank=U.shape;G,eg,eh,em,shards=collect(a,N+rank,p);old=np.load(a.old,allow_pickle=False);blocks=get_blocks(d,old);blocks.append((np.arange(d['dimension'],N),Tm))
    Tn=p['raw_transform_norm_gross_upper'];Un=p['U_upper'];Zn=p['Z_upper'];aug=sqrt_up(fsum(fprod(Tn,Tn),fprod(Un,Un)))
    H,et=transform(G,U,blocks,Tn,Un);del G
    rng=np.random.default_rng(887);x=rng.normal(size=N)+1j*rng.normal(size=N);x/=la.norm(x)
    for _ in range(30):x=H@x;x/=la.norm(x)
    z=max(float(np.vdot(x,H@x).real)*1.02,1e-8);tr=[];rho=None
    for _ in range(12):
        # z is a positive dyadic squared threshold. Only the PSD residual
        # certifies it, not the preceding power diagnostic.
        work,e=csum(z*np.eye(N),-H)
        try:l,rec=psd(work,0.,fsum(e,et));rho=(z,l,rec);break
        except la.LinAlgError:z*=1.12;tr.append(z)
    req(rho is not None,'normalized Gram PSD witness');z,l,rec=rho;del H
    mid=sqrt_up(fsum(fsum(z,max(0.,-l)),fprod(eg,fprod(aug,aug))));lin=fsum(mid,fprod(em,aug));total=sqrt_up(fsum(fprod(lin,lin),fprod(eh,fprod(aug,aug))))
    eps=p['gram_defect_upper'];gl=math.nextafter(1-eps,-math.inf);den=math.nextafter(math.sqrt(gl),-math.inf)
    req(F.from_float(den)**2<=F.from_float(gl),'outward energy conversion');g=float(up(total/den))
    kn,krec=verified_K(U,Z,Un,Zn);ku=float(pm(kn,sqrt_up(float(up(float(pa(1.,eps))/gl)))));K=ceil_rat(ku,7)
    s=F(p['s']);m=json.loads(a.mixed_dev.read_text(encoding='utf8'));bb=[F(z['production_upper']) for z in m['rows']]
    b0=nu(s)-F(2926024177057,338000000000000)-sum(math.comb(4,j)*s**j*(1-s)**(4-j)*bb[j] for j in range(5))
    aa=F(p['core_energy_lower']);b0=F(math.floor(b0*10**8),10**8);gg=ceil_rat(g,7)
    cand=[F(k,10**5) for k in range(1,int(min(aa,b0)*10**5)+1) if 4*(aa-F(k,10**5))*(b0-F(k,10**5))>=gg*gg]
    if cand:
        c=max(cand);sc={'classification':'CONTINUOUS_RANK_ONE_STABILIZED_ODD_INVERSE_AT_APPROXIMATE_BASE','a':str(aa),'b':str(b0),'g':str(gg),'c':str(c),'K':str(K),
            'determinant_slack':str(4*(aa-c)*(b0-c)-gg*gg),'inverse_ceiling':math.ceil(K/c)}
    else:sc={'classification':'CONTINUOUS_ODD_MIXED_GATE_FAILED','a':str(aa),'b':str(b0),'g':str(gg),'K':str(K)}
    out={'classification':'VALIDATED_COMPLEX_ODD_CONTINUOUS_MIXED_GRAM_INTEGRATION','s':str(s),'omega':p['omega'],'design_sha256':p['witness_sha256'],'shards':shards,
       'raw_gram_operator_error':eg,'raw_linear_map_error':em,'high_analytic_error':eh,'transform_operator_error':et,'augmented_transform_norm':aug,
       'squared_trial':z,'psd_lower_of_trial_minus_Gram':l,'gram_psd':rec,'continuous_mixed_energy_upper':g,'K_certificate':krec,'scalar':sc,'elapsed_seconds':time.perf_counter()-start}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(sc,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--mixed-dev',type=Path,required=True);p.add_argument('--shards',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
