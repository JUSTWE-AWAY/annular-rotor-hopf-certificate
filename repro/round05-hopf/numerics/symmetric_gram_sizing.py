"""Verified separate symmetric and thin correction mixed norms from existing Grams."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,math,time
import numpy as np
import scipy.linalg as la
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import fsum,fprod
from complex_bounds import cf,cmul,csum,herm,psd,ceil_rat
from certify_odd_inverse import acc2
from finite_schur import digest
from normalize_pencil import get_blocks

def bound(A,err):
    n=A.shape[0];rng=np.random.default_rng(9723);q=rng.normal(size=n)+1j*rng.normal(size=n);q/=la.norm(q)
    for _ in range(25):q=A@q;q/=la.norm(q)
    z=max(float(np.vdot(q,A@q).real)*1.03,1.e-10)
    for _ in range(15):
        v,e=csum(z*np.eye(n),-A)
        try:l,rec=psd(v,0.,fsum(e,err));return sqrt_up(fsum(z,max(0.,-l))),rec
        except la.LinAlgError:z*=1.2
    raise RuntimeError('PSD norm bound')

def main(a):
    req(not a.out.exists(),'fresh result');d=json.loads(a.layout.read_text(encoding='utf8'));p=json.loads((a.design/'status.json').read_text(encoding='utf8'));req(p['witness_sha256']==digest(a.design/'witness.npz'),'design identity');w=np.load(a.design/'witness.npz',allow_pickle=False);U=w['U'];N,r=U.shape;G=np.zeros((N,N),complex);H=np.zeros((r,r),complex);cover=set();rows=0;eg=eh=em2=0.;records=[]
    for f in a.shards:
        s=json.loads((f/'status.json').read_text(encoding='utf8'));req(s['design_sha256']==p['witness_sha256'],'same shared map');l,h=s['angular_range'];q=set(range(l,h));req(not q.intersection(cover),'disjoint ranges');cover|=q;rows+=s['rows'];fn=f/'gram-center.npz';req(digest(fn)==s['center_gram_sha256'],'Gram hash')
        with np.load(fn,allow_pickle=False) as z:A=z['G'];G,e=csum(G,A[:N,:N]);H,e1=csum(H,A[N:,N:]);del A
        eg=fsum(eg,fsum(fsum(e,e1),s['gram_roundoff_operator_upper']));eh=fsum(eh,s['high_analytic_quadratic_error_upper']);em2=fsum(em2,fsum(fprod(s['low_map_error_upper'],s['low_map_error_upper']),fprod(s['high_map_error_upper'],s['high_map_error_upper'])));records.append(digest(f/'status.json'))
    req(cover==set(range(0 if a.odd else 1,433)) and rows==(43444 if a.odd else 43134),'all rows');em=sqrt_up(em2);T=p['raw_transform_norm_gross_upper'];un=p['U_upper'];old=np.load(a.old,allow_pickle=False);blocks=get_blocks(d,old)
    if a.odd:blocks.append((np.arange(d['dimension'],N),w['Tmean']))
    # Use the same block transformations; no low-rank cross columns here.
    er=[];ec=[]
    for ids,tt in blocks:G[ids],e=cmul(tt.T,G[ids]);er.append(e)
    for ids,tt in blocks:G[:,ids],e=cmul(G[:,ids],tt);ec.append(e)
    A,e=herm(G);et=fsum(fsum(fprod(acc2(er),T),acc2(ec)),e);del G
    ez,rec=bound(A,et);del A;ec,rc=bound(H,0.);del H
    eps=p['gram_defect_upper'];low=math.nextafter(1-eps,-math.inf);den=math.nextafter(math.sqrt(low),-math.inf);req(F.from_float(den)**2<=F.from_float(low),'energy conversion')
    def complete(x,t):
        mid=sqrt_up(fsum(fprod(x,x),fprod(eg,fprod(t,t))));lin=fsum(mid,fprod(em,t));tot=sqrt_up(fsum(fprod(lin,lin),fprod(eh,fprod(t,t))));return ceil_rat(float(up(tot/den)),8)
    sym=complete(ez,T);corr=complete(fprod(ec,un),un);out={'classification':'VERIFIED_SEPARATE_SYMMETRIC_AND_THIN_CORRECTION_CONTINUOUS_MIXED_NORMS','odd':a.odd,'design_sha256':p['witness_sha256'],'shard_status_sha256':records,'symmetric_upper':str(sym),'fixed_correction_upper':str(corr),'sum_upper':str(sym+corr),'symmetric_psd':rec,'correction_psd':rc};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('separate symmetric and thin',float(sym),float(corr),float(sym+corr),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--shards',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--odd',action='store_true');main(p.parse_args())
