"""Arb-exact energy projection of smooth global eigenfunction witnesses.

The nested Stokes projection is trace interpolation. Core raw coordinates
are exact rational traces; shell coordinates subtract the exact coarse
Stokes interpolant on the containing coarse interval. The mean uses the
same independent nodal hats as the odd finite pencil.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time,zipfile
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from arb_cells import A,ub,flatten_balls,save_array,digest,req,shape_coeff,fund
from flint import ctx
from global_eigen_residual import trial,horner,eval_deriv

def trace(p,D,r):
    v=F(horner(p,r),D)/r;w=F(eval_deriv(p,r),D)-v;return A(v),A(w)

def project(d,q,D,ps):
    N=d['dimension'];nc=len(d['cells']);z=[A(0)]*(N+nc);M=len(ps)
    for mo in d['modes']:
        m=mo['m'];
        if m>M:continue
        p=ps[m-1];nodes=list(map(F,mo['core_nodes']));vals={r:trace(p,D,r) for r in nodes}
        for x,cs in mo['core_columns'].items():
            r=F(x)
            for j,(col,e) in enumerate(cs):z[col]=vals[r][j]/A(F(2)**e)
        for x,cs in mo['shell_columns'].items():
            r=F(x);j=next(j for j in range(len(nodes)-1) if nodes[j]<r<nodes[j+1]);l,u=nodes[j],nodes[j+1]
            ta,tb,C=shape_coeff(m,l,u);tt=A(r).log();v=list(vals[l])+list(vals[u]);coeff=[sum(C[i,k]*v[k] for k in range(4)) for i in range(4)];tg=trace(p,D,r)
            for k,(col,e) in enumerate(cs):
                h=sum(c*w for c,w in zip(coeff,fund(m,ta,tb,tt,k)));z[col]=(tg[k]-h)/A(F(2)**e)
    T=q[0][1]
    for i,(l,r,m) in enumerate(d['cells']):
        x=F(l);value=sum(F(v,D)*x**(j-1) for j,v in enumerate(T));z[N+i]=A(-8*value)
    return z

def main(a):
    req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True);t0=time.perf_counter();d=json.loads(a.layout.read_text(encoding='utf8'));w=json.loads(a.witness.read_text(encoding='utf8'));rows=[]
    for lab in ('primal','adjoint'):
        q,D,r,ps=trial(w,lab)
        for k in (0,1):rows.append(project(d,q[k],D,ps[k]))
    n=d['dimension']+len(d['cells']);mid,rad=flatten_balls(rows);f=a.out/'raw-projection.npz'
    with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        save_array(z,'mid',mid,(4,n));save_array(z,'rad',rad,(4,n))
    o={'classification':'EXACT_ARB_NODAL_ENERGY_PROJECTION_OF_GLOBAL_EIGEN_WITNESS','layout_sha256':digest(a.layout),'witness_sha256':digest(a.witness),'projection_sha256':digest(f),'order':['primal-real','primal-imag','adjoint-real','adjoint-imag'],'precision':ctx.prec,'dimension':n,'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print('PASS global exact projection',w['s'],o['elapsed_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--witness',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
