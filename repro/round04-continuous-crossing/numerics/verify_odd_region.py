"""Exact scalar extension of the continuous rank-one resolvent to a box."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math
from mixed_deviation import root,ceil

def req(c,s):
    if not c:raise RuntimeError(s)
def floor(x,d=12):
    D=10**d;return F((x.numerator*D)//x.denominator,D)
def nu(s):return (1-s)*F(2,77)+s*F(2,78)
def avg(s,v):return sum(math.comb(4,j)*s**j*(1-s)**(4-j)*v[j] for j in range(5))

def main(a):
    req(not a.out.exists(),'fresh certificate');inv=json.loads(a.inv.read_text(encoding='utf8'));mass=json.loads(a.mass.read_text(encoding='utf8'));m=json.loads(a.mixed.read_text(encoding='utf8'));base=json.loads(a.base.read_text(encoding='utf8'));req(inv['scalar']['classification']=='CONTINUOUS_RANK_ONE_STABILIZED_ODD_INVERSE_AT_APPROXIMATE_BASE','central continuous rank-one inverse')
    design=inv['design_sha256'];ac=[];gder=[];Kdiff=F(277,100)
    for p in a.cores:
        x=json.loads(p.read_text(encoding='utf8'));req(x['design_sha256']==design and x['j']==len(ac),'same odd finite core');ac.append(F(x['core_energy_lower']))
    for p in a.deriv:
        x=json.loads(p.read_text(encoding='utf8'));req(x['j']==len(gder) and F(x['Kdiff_energy_upper'])==Kdiff,'derivative coefficient identity');gder.append(F(x['odd_mixed_derivative_upper']))
    req(len(ac)==5 and len(gder)==4,'complete Bernstein lists');om=F(inv['omega']);s0=F(inv['s']);sl,sr=F(a.sl),F(a.sr);dx,dy=F(a.dx),F(a.dy);dz=root(dx*dx+dy*dy);req(om>dy and sl<=sr and F(base['s_interval'][0])<=sl<=sr<=F(base['s_interval'][1]),'certified steady and nonzero region')
    sd=max(abs(sl-s0),abs(sr-s0));H=F(mass['tested_trace_form_energy_upper']);ka=F(5,4)*dz/(om*(om-dy));aa=floor(min(ac)-dx*F(mass['tested_mass_real_change_energy_upper'])-dy*F(mass['tested_mass_imag_change_energy_upper'])-ka*H)
    prod=[F(x['production_upper']) for x in m['rows']];req(prod==sorted(prod),'production monotonic list');D1=F(mass['mass_tail_upper']);Mp=F(mass['mass_P_energy_upper']);bb=floor(nu(sr)-F(2926024177057,338000000000000)-avg(sr,prod)-dx*D1)
    gm=root(D1*Mp);gg=ceil(F(inv['scalar']['g'])+sd*max(gder)+(2*dx+Kdiff*dz)*gm,12);K=F(inv['scalar']['K'])
    cs=[F(k,10**5) for k in range(1,int(min(aa,bb)*10**5)+1) if 4*(aa-F(k,10**5))*(bb-F(k,10**5))>=gg*gg]
    req(cs,'positive common approximate-base test gate');c=max(cs);M=F(math.ceil(K/c));r=F(base['true_to_old_energy_upper']);defect=12*M*r;req(defect<1,'true-base perturbation Neumann');Mt=math.ceil(M/(1-defect))
    o={'classification':'RIGOROUS_CONTINUOUS_RANK_ONE_STABILIZED_ODD_INVERSE_ON_TRUE_STEADY_BRANCH_BOX','s_interval':[str(sl),str(sr)],'lambda_real_abs_upper':str(dx),'lambda_imag_center':str(om),'lambda_imag_radius':str(dy),
       'core_lower':str(aa),'tail_lower':str(bb),'mixed_upper':str(gg),'test_norm_upper':str(K),'coercivity':str(c),'determinant_slack':str(4*(aa-c)*(bb-c)-gg*gg),
       'approximate_base_inverse_ceiling':str(M),'true_base_energy_difference_upper':str(r),'true_base_perturbation_defect':str(defect),'true_stabilized_inverse_ceiling':Mt,
       'mass_cross_upper':str(gm),'base_parameter_mixed_lipschitz_upper':str(max(gder)),'design_sha256':design}
    a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print(o)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inv',type=Path,required=True);p.add_argument('--mass',type=Path,required=True);p.add_argument('--mixed',type=Path,required=True);p.add_argument('--base',type=Path,required=True)
    p.add_argument('--cores',type=Path,nargs=5,required=True);p.add_argument('--deriv',type=Path,nargs=4,required=True);p.add_argument('--sl',default='3/8');p.add_argument('--sr',default='11/16');p.add_argument('--dx',default='1/2500');p.add_argument('--dy',default='3/10000');p.add_argument('--out',type=Path,required=True);main(p.parse_args())
