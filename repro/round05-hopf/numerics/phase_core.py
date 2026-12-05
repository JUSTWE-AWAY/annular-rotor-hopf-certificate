"""Exact finite core of a frequency-monotone scalar-phase test."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from complex_bounds import csum,cscale,herm,psd,floor_rat
from cert_sine_gram import fsum,fprod
from finite_schur import digest,rational_ball
from mass_balance import matrices
from normalize_pencil import get_blocks

def main(a):
    req(not a.out.exists(),'fresh result');s,om,g=F(a.s),F(a.omega),F(a.gamma);req(om>0 and g>0 and F.from_float(float(g))==g,'dyadic phase');L,M,eps=matrices(a,s);N=L[0].shape[0];d=json.loads(a.layout.read_text(encoding='utf8'));old=np.load(a.old,allow_pickle=False);blocks=get_blocks(d,old)
    if a.odd:
        with np.load(a.mass,allow_pickle=False) as p:eta=p['eta'];Tmean=p['Tmean']
        blocks.append((np.arange(d['dimension'],N),Tmean));H=mm(exact(eta[:,None]),exact(eta[None,:]))
    else:H=(np.zeros((N,N)),np.zeros((N,N)))
    W=minus(times(M,rational_ball(g*om)),times(H,rational_ball(g*F(5,4)/om)))
    hr,ee=herm(L[0].astype(complex));j,e=csum(L[0].astype(complex),-L[0].T.astype(complex));j,e1=cscale(j,-.5j*float(g));Z,e2=csum(hr,j);Z,e3=csum(Z,W[0].astype(complex))
    rad=fsum(fprod(1+float(g),norm_entry(L[1])),norm_entry(W[1]))
    rad=fsum(rad,fsum(ee,fprod(.5*float(g),e)));rad=fsum(rad,fsum(e1,fsum(e2,e3)))
    # The positive eigenvalue target is only a design; dyadic Cholesky
    # residual with input/operator errors certifies the actual inequality.
    found=None
    for t in (.020,.018,.016,.014,.012,.010,.008,.006,.004,.002):
        try:l,rec=psd(Z,t,rad)
        except la.LinAlgError:continue
        l=math.nextafter(l/float(pa(1.,eps)),-math.inf)
        if l>0:found=(l,rec,t);break
    req(found is not None,'positive phase core');l,rec,t=found;tn=max(norm_ball(exact(T)) for ids,T in blocks);out={'classification':'VERIFIED_FINITE_SCALAR_PHASE_COERCIVITY_CORE','odd':a.odd,'s':str(s),'omega':str(om),'gamma':str(g),'layout_sha256':digest(a.layout),'energy_core_lower':str(floor_rat(l,9)),'gram_defect_upper':eps,'raw_transform_norm_gross_upper':tn,'core_PSD':rec,'target':t};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('phase core',out['energy_core_lower'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('layout','old','old-status','mass','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--s',default='594021/1048576');p.add_argument('--omega',default='26');p.add_argument('--gamma',default='1/64');p.add_argument('--odd',action='store_true');main(p.parse_args())
