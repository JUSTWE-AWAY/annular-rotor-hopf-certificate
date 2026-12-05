"""Exact energy and elementary continuation certificate around frozen Re77."""
from fractions import Fraction as F
from pathlib import Path
import argparse, hashlib, json, math, sys, time
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'round02-continuum'/'numerics'))
from verify_base_residual import reconstruct, conv, add, scale, log8_interval, polynomial_interval, req


def exact_energy(ps,D,loglo,loghi):
    # a(U,U)= pi integral_1^8 r^-3 [4 (r^2 D_rr)^2+
    # (2 r^2 D_rphi)^2] dr, with the angular factors integrated.
    c0=F(0);c1=0
    for m,p in enumerate(ps,1):
        a=[2*m*(j-1)*c for j,c in enumerate(p)]
        b=[(-m*m+2*j-j*j)*c for j,c in enumerate(p)]
        coeff=add(conv(a,a),conv(b,b))
        for j,v in enumerate(coeff):
            if j==2:c1+=v
            elif v:c0+=F(v,j-2)*(F(8)**(j-2)-1)
    lo,hi=polynomial_interval([c0,F(c1)],loglo,loghi)
    req(lo>0,'positive exact squared energy')
    return F(157,50)*lo/(D*D),F(22,7)*hi/(D*D)


def main(a):
    req(not a.out.exists(),'fresh evidence');t0=time.perf_counter()
    u=json.loads(a.base.read_text(encoding='utf8'));ps,D=reconstruct(u);l,h=log8_interval(600)
    lo,hi=exact_energy(ps,D,l,h);E=F(81,10);req(hi<E*E,'a priori exact energy upper')
    d=F(903125555063,10**18);C=F(21,5);M=F(180);r=F(1,2000);dt=F(1,10**7)
    self_bound=M*(d+dt*(E+r)+C*r*r);contract=M*(dt+2*C*r)
    req(self_bound<r and contract<1,'uniform Newton ball')
    nu=F(2,77);loRe=2/(nu+dt);hiRe=2/(nu-dt)
    report={'classification':'EXACT_PARAMETER_UNIFORM_CONTRACTION_GATE','reference_sha256':hashlib.sha256(a.base.read_bytes()).hexdigest(),
        'energy_square_lower_decimal':str(float(lo)),'energy_square_upper_decimal':str(float(hi)),
        'energy_square_upper_ceiling':str(F(6561,100)),'energy_upper':str(E),
        'reference_inverse_ceiling':str(M),'frozen_residual_upper':str(d),'nonlinearity_ceiling':str(C),
        'viscosity_radius':str(dt),'uniform_ball_radius':str(r),'uniform_self_map_bound':str(self_bound),
        'uniform_contraction_upper':str(contract),'Re_range_closed':[str(loRe),str(hiRe)],
        'Re_range_display':[float(loRe),float(hiRe)],'state_inverse_upper':str(M/(1-contract)),
        'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8');print('PASS',report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
