"""Rigorous interval accumulation/normalization of the exact parity forms.

The frozen nonzero normalized coordinates are reused verbatim. Mean
swirl whitening is a new dyadic witness and is checked, not assumed.
For deviation runs only convection is output; geometry/mass are fixed.
"""
from pathlib import Path
import argparse,json,sys,time,hashlib
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from finite_schur import digest

def zero(n):return np.zeros((n,n)),np.zeros((n,n))
def sub(x,ix):return x[0][ix],x[1][ix]
def assign(x,ix,y):x[0][ix]=y[0];x[1][ix]=y[1]

def get_blocks(d,norm):
    rows=[]
    for mo in d['modes']:
        for lab in ('core','shell'):
            ids=np.array([p[0] for rr in mo[lab+'_columns'].values() for p in rr],dtype=int)
            if not len(ids):continue
            rows.append((ids,norm[f'T_{mo["m"]}_{lab}']))
    return rows

def transform(a,blocks):
    allids=np.arange(a[0].shape[0]);
    for ids,t in blocks:
        ix=np.ix_(ids,allids);assign(a,ix,mm(exact(t.T),sub(a,ix)))
    for ids,t in blocks:
        ix=np.ix_(allids,ids);assign(a,ix,mm(sub(a,ix),exact(t)))
    return a

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True);d=json.loads(a.layout.read_text(encoding='utf8'));N=d['dimension'];nc=len(d['cells'])
    st=json.loads((a.cells/'status.json').read_text(encoding='utf8'));req(st['layout_sha256']==digest(a.layout) and st['classification']=='VALIDATED_EXACT_PHYSICAL_MASS_AND_PARITY_CELL_FORMS' and st['range']==[0,nc],'complete cell matrices')
    odd=st['parity']=='odd';dev=st['deviation_index'] is not None;n=N+(nc if odd else 0);c=zero(n)
    full=odd and not dev;G0=zero(nc) if full else None;M=zero(n) if full else None
    for z in st['cells']:
        i=z['cell'];p=a.cells/f'forms-{i:03d}.npz';req(digest(p)==z['sha256'],'cell hash')
        with np.load(p,allow_pickle=False) as w:
            ids=w['ids'];ix=np.ix_(ids,ids);assign(c,ix,plus(sub(c,ix),(w['C'],w['Cr'])))
            if full:
                assign(M,ix,plus(sub(M,ix),(w['M'],w['Mr'])))
                k=np.flatnonzero(ids>=N);mmx=np.ix_(ids[k]-N,ids[k]-N);local=np.ix_(k,k);assign(G0,mmx,plus(sub(G0,mmx),(w['G'][local],w['Gr'][local])))
        if i%10==9 or i==nc-1:print('assembled',st['parity'],st['deviation_index'],i,flush=True)
    old=np.load(a.old,allow_pickle=False);blocks=get_blocks(d,old);Tmean=None;eps=None
    if odd:
        if full:
            H=(G0[0]+G0[0].T)*.5;L=la.cholesky(H,lower=True,check_finite=True);Tmean=la.solve_triangular(L.T,np.eye(nc),lower=False,check_finite=True)
            Gm=mm(mm(exact(Tmean.T),G0),exact(Tmean));eps=norm_ball(minus(Gm,exact(np.eye(nc))));req(eps<1e-5,'positive checked mean Gram')
        else:
            req(a.odd_anchor is not None,'frozen mean coordinate witness')
            ast=json.loads((a.odd_anchor/'status.json').read_text(encoding='utf8'));req(ast['normalized_sha256']==digest(a.odd_anchor/'normalized.npz'),'anchor hash')
            with np.load(a.odd_anchor/'normalized.npz',allow_pickle=False) as f:Tmean=f['Tmean']
        blocks.append((np.arange(N,n),Tmean))
    c=transform(c,blocks);arrays={'C':c[0],'Cr':c[1]}
    if full:
        M=transform(M,blocks);G=zero(n);G[0][:N,:N]=old['G'];G[1][:N,:N]=old['Gr'];G[0][N:,N:]=Gm[0];G[1][N:,N:]=Gm[1]
        eta=np.zeros(n);eta[N:]=Tmean[0]/8 # dividing by a power of two, exact in this normal range
        req(np.all(np.isfinite(eta)) and np.all(eta[N:]*8==Tmean[0]),'exact structural trace vector')
        arrays.update(G=G[0],Gr=G[1],M=M[0],Mr=M[1],eta=eta,Tmean=Tmean)
    outp=a.out/'normalized.npz';np.savez_compressed(outp,**arrays)
    result={'classification':'VALIDATED_NORMALIZED_FINITE_PARITY_FORMS','cell_status_sha256':digest(a.cells/'status.json'),'layout_sha256':digest(a.layout),'old_normalized_sha256':digest(a.old),
        'parity':st['parity'],'deviation_index':st['deviation_index'],'dimension':n,'normalized_sha256':digest(outp),'convection_radius_norm_upper':norm_entry(c[1]),
        'mean_gram_defect_upper':eps,'elapsed_seconds':time.perf_counter()-t0}
    if full:result['physical_mass_radius_norm_upper']=norm_entry(M[1]);result['physical_mass_norm_gross_upper']=norm_ball(M)
    (a.out/'status.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print('PASS',result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',type=Path,required=True);p.add_argument('--cells',type=Path,required=True);p.add_argument('--old',type=Path,required=True);p.add_argument('--odd-anchor',type=Path);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
