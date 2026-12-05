"""Exact weighted envelopes of all four derivative Bernstein coefficients."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time
sys.dont_write_bytecode=True
from path_rational import bern,reconstruct,digest,req,nu
from verify_refined_path import diff
from mixed_deviation import bounds,root,ceil
from verify_base_residual import strain_tail

def main(a):
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();p=json.loads(a.path.read_text(encoding='utf8'));d=json.loads(a.layout.read_text(encoding='utf8'));K=F(a.Kdiff)
    j=a.j;req(0<=j<=3,'cubic derivative Bernstein index');u,D=reconstruct(bern(p,j+1));v,E=reconstruct(bern(p,j));w,H=diff(u,D,v,E);w=[[4*x for x in row] for row in w]
    t=strain_tail(w,H,nu(F(j,4)),6,[]);z=bounds(t,d);q=z['multiplication_square_upper'];co=2*root(F(q['strain_odd']))+K*(root(F(z['transport_square_upper']))+root(F(q['gradient_odd'])))
    res={'classification':'EXACT_WEIGHTED_DERIVATIVE_BERNSTEIN_COEFFICIENT_ENVELOPE','j':j,'path_sha256':digest(a.path),'layout_sha256':digest(a.layout),'tail':t,'bounds':z,'Kdiff_energy_upper':str(K),'odd_mixed_derivative_upper':str(ceil(co,12)),'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(res,indent=2)+'\n',encoding='utf8');print('PASS',j,float(co),float(F(z['production_upper'])),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,required=True);p.add_argument('--layout',type=Path,required=True);p.add_argument('--j',type=int,required=True);p.add_argument('--Kdiff',default='277/100');p.add_argument('--out',type=Path,required=True);main(p.parse_args())
