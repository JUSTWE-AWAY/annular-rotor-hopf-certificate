"""Exact continuous dual norms of A_s q and A_s^* p at a fixed witness."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time
sys.dont_write_bytecode=True
from global_eigen_residual import trial,velocities,convection,force_coeff,mean_norm,pi_bounds,interval_add,interval_const,interval_mul,absupper
from path_rational import digest,req,log8_interval,norm_for_mode,ceil_sqrt,ceil_frac
from global_sensitivity import base_derivative
from verify_base_residual import integral_poly,dict_conv,polynomial_interval

def main(a):
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();w=json.loads(a.witness.read_text(encoding='utf8'));path=json.loads(a.path.read_text(encoding='utf8'));req(w['path_sha256']==digest(a.path),'same parameter path');s=F(w['s']);vis=F(2,78)-F(2,77)
    base,Db=base_derivative(path,s);base=[velocities(p,m) for m,p in enumerate(base,1)];q,D,rates,_=trial(w,a.which);lo,hi=log8_interval(a.log_bits);pilo,pihi=pi_bounds();tot=F(0);lift=[]
    for part in (0,1):
        C,L=convection(base,q[part],a.which);f,S=force_coeff(C,L,q[part],q[1-part],Db,D,vis,F(0),F(0),a.which);tot+=2*pihi*mean_norm(f[0],S,lo,hi)
        a0={i-1:F(v,S) for i,v in enumerate(f[0]) if v};z=integral_poly(dict_conv(a0,{-1:F(-64,63),1:F(1,63)}),0);b=polynomial_interval(z,lo,hi);trace=sum((i-2)*v for i,v in enumerate(q[part][0][1]));b=interval_add(b,interval_const(vis*F(trace,D)));lift.append(interval_mul((2*pilo,2*pihi),b))
        u=F(0)
        for m,z in enumerate(f[1:],1):
            _,v,_=norm_for_mode(m,z,S,lo,hi);u+=v
            if m%80==0:print(a.which,part,m,float(u),flush=True)
        tot+=pihi*u
    tot+=(absupper(lift[0])**2+absupper(lift[1])**2)/(F(256,63)*pilo);res=ceil_sqrt(tot,15)
    out={'classification':'RIGOROUS_CONTINUOUS_FIXED_VECTOR_PARAMETER_DERIVATIVE_ACTION','s':str(s),'which':a.which,'path_sha256':digest(a.path),'witness_sha256':digest(a.witness),'action_dual_upper':str(res),'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS parameter action',a.which,float(res),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,required=True);p.add_argument('--witness',type=Path,required=True);p.add_argument('--which',choices=['primal','adjoint'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--log-bits',type=int,default=2200);main(p.parse_args())
