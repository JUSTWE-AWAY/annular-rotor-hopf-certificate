"""Arb enclosures of mean-swirl Stokes hats and TRUE physical mass weights.

Nonzero-mode trace shapes and the Gauss brackets are frozen round-03 data.
Only new mean shapes/physical mass appear here; no spectral assumptions.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse, json, sys, time, zipfile
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from arb_cells import A,ub,flatten_balls,save_array,digest,req
from arb_weights import weights
from flint import arb,ctx

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True)
    d=json.loads(a.layout.read_text(encoding='utf8'));old=json.loads(a.brackets.read_text(encoding='utf8'))
    req(old['layout_sha256']==digest(a.layout) and old['order']==64,'frozen Gauss exact roots and layout')
    G=weights([tuple(map(F,row)) for row in old['gauss_brackets']]);n=d['dimension'];pi=arb.pi();scale=A(F(1,8));rows=[]
    cells=[(F(x),F(y),m) for x,y,m in d['cells']];N=len(cells);req(all(cells[i][1]==cells[i+1][0] for i in range(N-1)),'partition')
    for i,(l,r,cutoff) in enumerate(cells):
        ta=A(l).log();tb=A(r).log();tc=(ta+tb)/2;h=(tb-ta)/2;rho=2*h
        tt=[tc+h*x for x,w in G];rr=[t.exp() for t in tt];w=[h*z for x,z in G]
        den=(tb-ta).sinh();req(den>0,'positive mean interpolation determinant')
        ids=[];sm=[];sa=[];zero=[A(0)]*64
        # The last physical node is excluded (outer trace zero). The first
        # coefficient has exact eta=1/8; all other nodal traces eta=0.
        for j in (i,i+1):
            if j==N:continue
            ids.append(n+j)
            if j==i:
                b=[-scale*(tb-t).sinh()/den for t in tt];bt=[scale*(tb-t).cosh()/den for t in tt]
            else:
                b=[-scale*(t-ta).sinh()/den for t in tt];bt=[-scale*(t-ta).cosh()/den for t in tt]
            sup=scale*(h+rho).exp()/den
            # T is negative physical tangential velocity, consistently
            # with the choice odd amplitudes (R sin, -T cos).
            sm.extend([zero,zero,zero,zero,b,zero,bt]);sa.extend([0.,0.,0.,0.,ub(sup),0.,ub(sup)])
        em,er=flatten_balls([[pi*v*z*z for v,z in zip(w,rr)]]);rm,rad=flatten_balls([rr]);mids,rads=flatten_balls(sm)
        qm=ub(pi*(tc+rho).exp()**2*8*h/2**128)
        dest=a.out/f'geom-{i:03d}.npz'
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            save_array(z,'ids',ids,(len(ids),),'<i4');save_array(z,'shape_mid',mids,(len(ids),7,64));save_array(z,'shape_rad',rads,(len(ids),7,64));save_array(z,'shape_abs',sa,(len(ids),7))
            save_array(z,'mweight_mid',em,(64,));save_array(z,'mweight_rad',er,(64,));save_array(z,'r_mid',rm,(64,));save_array(z,'r_rad',rad,(64,));save_array(z,'r_abs',[ub((tc+rho).exp())],(1,));save_array(z,'qcoef',[qm],(1,))
        rows.append({'cell':i,'sha256':digest(dest),'ids':ids})
    out={'classification':'VALIDATED_MEAN_HATS_AND_PHYSICAL_R2_MASS_GEOMETRY','layout_sha256':digest(a.layout),'gauss_status_sha256':digest(a.brackets),'order':64,'arb_precision':ctx.prec,'dimension':n+N,'nonzero_dimension':n,'mean_scale':'1/8','mean_nodes':N,'mean_inner_index':n,'cells':rows,'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS mean/physical mass geometry',len(rows),out['elapsed_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',type=Path,required=True);p.add_argument('--brackets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
