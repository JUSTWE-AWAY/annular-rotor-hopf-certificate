"""Exact physical angular/radial L-infinity bounds for the M160 base."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,math,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'))
from path_rational import at,reconstruct,digest,req,ceil_frac
from global_eigen_residual import velocities
from refined_action_envelope import envelope
from mixed_deviation import logup,root

def main(a):
    req(not a.out.exists(),'fresh result');t0=time.perf_counter();p=json.loads(a.path.read_text(encoding='utf8'));s=F(a.s);g,D=reconstruct(at(p,s));L=len(g[0]);z=([0]*L,[0]*L,[0]*L,[0]*L);q=[[z]+[velocities(x,m) for m,x in enumerate(g,1)],[z for _ in range(len(g)+1)]];o={}
    for k in ('velocity','strain'):
        v=envelope(q,D,k,a.depth,a.steps,1<<20,1<<24,even=True);power=1 if k=='velocity' else 2;u=max(y/(1+F(7*i,len(v)))**power for i,y in enumerate(v));o[k]={'scaled_cell_upper':[str(x) for x in v],'physical_sup_upper':str(ceil_frac(u,15))};print(k,float(u),flush=True)
    d=json.loads(a.layout.read_text(encoding='utf8'));N=len(o['velocity']['scaled_cell_upper']);v=list(map(F,o['velocity']['scaled_cell_upper']));tr=F(0)
    for l,h,m in d['cells']:
        l,h=F(l),F(h);hh=logup(h/l);d0=hh**2/F(157,50)**2;di=max(d0,F(1,m*m)) if m else 4*d0;js=[j for j in range(N) if l<1+F(7*(j+1),N) and h>1+F(7*j,N)];tr=max(tr,max(v[j] for j in js)**2*di)
    out={'classification':'RIGOROUS_EXACT_BASE_PHYSICAL_POINTWISE_AND_TAIL_PRODUCT_ENVELOPES','s':str(s),'path_sha256':digest(a.path),'layout_sha256':digest(a.layout),'depth':a.depth,'angular_steps':a.steps,'bounds':o,'tail_weak_adjoint_action_upper':str(root(2*tr)),'elapsed_seconds':time.perf_counter()-t0};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('tail action',float(root(2*tr)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,required=True);p.add_argument('--layout',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--s',default='594021/1048576');p.add_argument('--depth',type=int,default=6);p.add_argument('--steps',type=int,default=256);main(p.parse_args())
