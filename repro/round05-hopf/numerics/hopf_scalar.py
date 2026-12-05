"""Exact cubic scalar for the smooth approximate Hopf witnesses."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'))
from path_rational import digest,req,log8_interval,norm_for_mode,ceil_sqrt,ceil_frac
from global_eigen_residual import trial,pi_bounds,interval_add,interval_mul,interval_const,absupper
from global_sensitivity import complex_force,dot_force,ca,cs,cc,absb
from global_pair import derivative_pair,rat_bounds
from hopf_residual import htrial

def force_norm(f,D,lo,hi,pi):
    a=F(0)
    for part in (0,1):
        for m,(u,v) in enumerate(f[part][1:],1):
            z=[m*x+(j-2)*y for j,(x,y) in enumerate(zip(u,v))];_,r,_=norm_for_mode(m,z,D,lo,hi);a+=r
    return ceil_sqrt(pi*a,15)

def complex_h_force(f,Df,h,Dh,lo,hi,pilo,pihi):
    a=dot_force(f,Df,h[0],Dh,lo,hi,pilo,pihi);b=dot_force(f,Df,h[1],Dh,lo,hi,pilo,pihi);return ca(a,cc(b,F(0),F(1)))

def main(a):
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();w=json.loads(a.witness.read_text(encoding='utf8'));h=json.loads(a.corrections.read_text(encoding='utf8'));req(h['eigen_witness_sha256']==digest(a.witness),'same eigen seed')
    q,D,_,_=trial(w,'primal');p,E,_,_=trial(w,'adjoint');req(D==E,'same polynomial scaling');qc=[q[0],[[[-x for x in row] for row in v] for v in q[1]]];lo,hi=log8_interval(a.log_bits);pilo,pihi=pi_bounds();f=complex_force(q,p);fc=complex_force(qc,p);Df=2*D*D;g11,D11,h11=htrial(h,'h11');g20,D20,h20=htrial(h,'h20')
    A=complex_h_force(f,Df,h11,D11,lo,hi,pilo,pihi);B=complex_h_force(fc,Df,h20,D20,lo,hi,pilo,pihi);G=ca(cs(A,F(2)),cs(B,F(-1)));n=force_norm(f,Df,lo,hi,pihi);nc=force_norm(fc,Df,lo,hi,pihi)
    ww={**w,'lambda_real':'0'};dr,di,_,_=derivative_pair(ww);num=interval_add(interval_mul(G[0],dr),interval_mul(G[1],di));den=interval_add(interval_mul(dr,dr),interval_mul(di,di));req(den[0]>0,'mass pairing nonzero');z=interval_mul(num,(1/den[1],1/den[0]));om=F(w['lambda_imag']);v=(z[0]/(2*om),z[1]/(2*om))
    ret={'classification':'EXACT_CUBIC_SCALAR_FOR_SMOOTH_APPROXIMATE_HOPF_WITNESSES_NOT_TRUE_COEFFICIENT','s':w['s'],'witness_sha256':digest(a.witness),'correction_sha256':digest(a.corrections),
       'cubic_numerator_real_interval':rat_bounds(G[0]),'cubic_numerator_imag_interval':rat_bounds(G[1]),'mass_pair_real_interval':rat_bounds(dr),'mass_pair_imag_interval':rat_bounds(di),
       'first_lyapunov_approximate_witness_interval':rat_bounds(v),'h11_functional_norm_upper':str(n),'h20_functional_norm_upper':str(nc),'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(ret,indent=2)+'\n',encoding='utf8');print('PASS approximate cubic scalar',ret['first_lyapunov_approximate_witness_interval'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--witness',type=Path,required=True);p.add_argument('--corrections',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--log-bits',type=int,default=2600);main(p.parse_args())
