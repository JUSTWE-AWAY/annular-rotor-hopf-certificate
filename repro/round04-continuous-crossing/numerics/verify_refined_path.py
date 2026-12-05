"""Exact energy comparison of two quartic dyadic approximations."""
from fractions import Fraction as F
from pathlib import Path
import argparse,json,math,time,sys
sys.dont_write_bytecode=True
from path_rational import bern,reconstruct,digest,req,log8_interval,ceil_sqrt,ceil_frac
from verify_parameter_local import exact_energy

def diff(ps,ds,qs,dq):
    D=math.lcm(ds,dq);m=max(len(ps),len(qs));n=max(len(ps[0]),len(qs[0]));out=[]
    for j in range(m):
        a=ps[j] if j<len(ps) else [];b=qs[j] if j<len(qs) else []
        out.append([(a[i]*(D//ds) if i<len(a) else 0)-(b[i]*(D//dq) if i<len(b) else 0) for i in range(n)])
    return out,D

def main(a):
    req(not a.out.exists(),'fresh evidence');lo,hi=log8_interval(2200);t0=time.perf_counter();old=json.loads(a.old.read_text(encoding='utf8'));new=json.loads(a.new.read_text(encoding='utf8'));ds=[];der=[];dder=[];cur=None;prevdiff=None
    for j in range(5):
        p,D=reconstruct(bern(old,j));q,E=reconstruct(bern(new,j));w,H=diff(q,E,p,D);l,u=exact_energy(w,H,lo,hi);ds.append(ceil_sqrt(u,15));currentdiff=(w,H)
        if prevdiff is not None:
            w0,H0=diff(*currentdiff,*prevdiff);_,u0=exact_energy(w0,H0,lo,hi);dder.append(4*ceil_sqrt(u0,15))
        prevdiff=currentdiff
        if cur is not None:
            w,H=diff(q,E,*cur);l,u=exact_energy(w,H,lo,hi);der.append(4*ceil_sqrt(u,15))
        cur=(q,E);print('Bernstein',j,'energy distance upper',float(ds[-1]),flush=True)
    out={'classification':'EXACT_UNIFORM_ENERGY_DISTANCE_OF_TWO_DYADIC_PARAMETER_PATHS','old_path_sha256':digest(a.old),'new_path_sha256':digest(a.new),
       'bernstein_difference_norm_upper':[str(x) for x in ds],'uniform_difference_norm_upper':str(max(ds)),
       'new_derivative_bernstein_energy_upper':[str(x) for x in der],'new_derivative_energy_upper':str(max(der)),
       'derivative_difference_bernstein_energy_upper':[str(x) for x in dder],'uniform_derivative_difference_energy_upper':str(max(dder)),'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
