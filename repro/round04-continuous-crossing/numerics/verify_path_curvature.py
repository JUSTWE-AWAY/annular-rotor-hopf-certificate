"""Exact energy curvature bound for a quartic Bernstein velocity path."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time
sys.dont_write_bytecode=True
from path_rational import bern,reconstruct,digest,req,log8_interval,ceil_sqrt
from verify_parameter_local import exact_energy

def main(a):
    req(not a.out.exists(),'fresh output');p=json.loads(a.path.read_text(encoding='utf8'));L=[];D=None;lo,hi=log8_interval(2200);t0=time.perf_counter()
    for j in range(5):
        x,E=reconstruct(bern(p,j));req(D is None or D==E,'common path denominator');D=E;L.append(x)
    z=[]
    for j in range(3):
        w=[[12*(c-2*b+a0) for a0,b,c in zip(x,y,t)] for x,y,t in zip(L[j],L[j+1],L[j+2])];_,u=exact_energy(w,D,lo,hi);z.append(ceil_sqrt(u,15))
    o={'classification':'RIGOROUS_GLOBAL_ENERGY_CURVATURE_UPPER_OF_QUARTIC_WITNESS','path_sha256':digest(a.path),'second_derivative_bernstein_energy_upper':[str(v) for v in z],'second_derivative_energy_upper':str(max(z)),'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print(o)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
