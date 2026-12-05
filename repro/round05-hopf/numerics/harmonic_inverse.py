"""Strict unmodified continuous even harmonic inverse, if joint gate closes."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import fsum,fprod
from complex_bounds import cf,cmul,csum,psd,ceil_rat
from certify_odd_inverse import transform
from finite_schur import digest
from normalize_pencil import get_blocks
from path_rational import nu

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh result');a.out.mkdir(parents=True);d=json.loads(a.layout.read_text(encoding='utf8'));p=json.loads((a.design/'status.json').read_text(encoding='utf8'));req(p['witness_sha256']==digest(a.design/'witness.npz'),'design identity')
    with np.load(a.design/'witness.npz',allow_pickle=False) as w:U=w['U']
    N,r=U.shape;G=np.zeros((N+r,N+r),complex);cover=set();rows=0;eg=eh=em2=0.;receipts=[]
    for f in a.shards:
        s=json.loads((f/'status.json').read_text(encoding='utf8'));req(s['classification']=='VALIDATED_COMPLEX_AUGMENTED_EVEN_HARMONIC_MIXED_GRAM_SHARD' and s['design_sha256']==p['witness_sha256'],'same harmonic witness');l,h=s['angular_range'];q=set(range(l,h));req(not q.intersection(cover),'disjoint ranges');cover|=q;rows+=s['rows'];fn=f/'gram-center.npz';req(digest(fn)==s['center_gram_sha256'],'Gram hash')
        with np.load(fn,allow_pickle=False) as z:G,e=csum(G,z['G'])
        eg=fsum(eg,fsum(e,s['gram_roundoff_operator_upper']));eh=fsum(eh,s['high_analytic_quadratic_error_upper']);em2=fsum(em2,fsum(fprod(s['low_map_error_upper'],s['low_map_error_upper']),fprod(s['high_map_error_upper'],s['high_map_error_upper'])));receipts.append({'range':[l,h],'status_sha256':digest(f/'status.json'),'gram_sha256':s['center_gram_sha256']})
    req(cover==set(range(1,433)) and rows==43134,'all angular and radial rows');em=sqrt_up(em2);T=p['raw_transform_norm_gross_upper'];un=p['U_upper'];aug=sqrt_up(fsum(fprod(T,T),fprod(un,un)))
    old=np.load(a.old,allow_pickle=False);H,et=transform(G,U,get_blocks(d,old),T,un);del G;rg=np.random.default_rng(421);v=rg.normal(size=N)+1j*rg.normal(size=N);v/=la.norm(v)
    for _ in range(30):v=H@v;v/=la.norm(v)
    z=max(float(np.vdot(v,H@v).real)*1.02,1e-8);rec=None
    for j in range(12):
        w,e=csum(z*np.eye(N),-H)
        try:l,ps=psd(w,0.,fsum(e,et));rec=(l,ps);break
        except la.LinAlgError:z*=1.12
    req(rec is not None,'normalized harmonic Gram PSD');l,ps=rec;del H
    mid=sqrt_up(fsum(fsum(z,max(0.,-l)),fprod(eg,fprod(aug,aug))));lin=fsum(mid,fprod(em,aug));tot=sqrt_up(fsum(fprod(lin,lin),fprod(eh,fprod(aug,aug))));eps=p['gram_defect_upper'];low=math.nextafter(1-eps,-math.inf);den=math.nextafter(math.sqrt(low),-math.inf);req(F.from_float(den)**2<=F.from_float(low),'energy conversion');g=float(up(tot/den));gg=ceil_rat(g,7)
    m=json.loads(a.mixed_dev.read_text(encoding='utf8'));bb=[F(x['production_upper']) for x in m['rows']];s=F(p['s']);b=nu(s)-F(2926024177057,338000000000000)-sum(math.comb(4,j)*s**j*(1-s)**(4-j)*bb[j] for j in range(5));b=F(math.floor(b*10**8),10**8);aa=F(p['core_energy_lower']);K=F(p['test_norm_energy_upper']);cs=[F(k,10**5) for k in range(1,int(min(aa,b)*10**5)+1) if 4*(aa-F(k,10**5))*(b-F(k,10**5))>=gg*gg]
    sc={'classification':'CONTINUOUS_UNMODIFIED_EVEN_HARMONIC_INVERSE_AT_APPROXIMATE_BASE' if cs else 'HARMONIC_JOINT_GATE_FAILED','a':str(aa),'b':str(b),'g':str(gg),'K':str(K)}
    if cs:
        c=max(cs);sc.update(c=str(c),inverse_ceiling=math.ceil(K/c),determinant_slack=str(4*(aa-c)*(b-c)-gg*gg))
    out={'classification':'RIGOROUS_EVEN_HARMONIC_MIXED_GRAM_INTEGRATION','s':p['s'],'omega':p['omega'],'design_sha256':p['witness_sha256'],'shards':receipts,'raw_gram_error':eg,'raw_linear_error':em,'high_analytic_error':eh,'transform_error':et,'squared_trial':z,'psd':ps,'mixed_energy_upper':g,'scalar':sc,'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(sc,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--mixed-dev',type=Path,required=True);p.add_argument('--shards',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
