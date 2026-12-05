"""Exact inverse/steady/derivative error improvement via a closer witness."""
from fractions import Fraction as F
from pathlib import Path
import argparse,json,math

def req(x,s):
    if not x:raise RuntimeError(s)
def ceil(x,d=18):
    D=10**d;return F(-((-x.numerator*D)//x.denominator),D)

def main(a):
    req(not a.out.exists(),'fresh evidence');o=json.loads(a.old_branch.read_text(encoding='utf8'));w=json.loads(a.distance.read_text(encoding='utf8'));p=json.loads(a.residual.read_text(encoding='utf8'));req(w['new_path_sha256']==p['path_sha256'],'same refined path')
    C=F(21,5);M0=F(o.get('original_inverse_ceiling',o.get('refined_original_inverse_ceiling')));oldr=F(o.get('steady_radius',o.get('refined_steady_radius')));d0=F(w['uniform_difference_norm_upper']);sl,sr=map(F,o['s_interval']);N=p['subintervals'];ix=range(int(sl*N),int(sr*N));d=max(F(p['subinterval_residual_upper'][i]) for i in ix);dd=max(F(p['subinterval_derivative_residual_upper'][i]) for i in ix)
    k=2*M0*C*d0;req(k<1,'perturbation of old original inverse');M=F(math.ceil(M0/(1-k)));r=None
    for j in range(1001,2001):
        r0=ceil(F(j,1000)*M*d,18)
        if M*(d+C*r0*r0)<r0 and 2*M*C*r0<1:r=r0;break
    req(r is not None and d0+r<oldr,'refined root same old ball')
    true_inv=M/(1-2*M*C*r);up=F(w['new_derivative_energy_upper']);dnu=F(2,77)-F(2,78);der=ceil(true_inv*(dd+(2*C*up+dnu)*r),15)
    out={'classification':'RIGOROUS_REFINED_CONTINUOUS_STEADY_AND_PARAMETER_DERIVATIVE_ERRORS','s_interval':o['s_interval'],'Re_interval':o['Re_interval'],
       'old_path_sha256':w['old_path_sha256'],'new_path_sha256':w['new_path_sha256'],
       'old_inverse_ceiling':str(M0),'old_to_refined_energy_upper':str(d0),'refined_original_inverse_ceiling':str(M),'refined_uniform_residual_upper':str(d),
       'refined_steady_radius':str(r),'refined_contraction_upper':str(2*M*C*r),'true_to_old_energy_upper':str(d0+r),'true_even_derivative_inverse_upper':str(ceil(true_inv,12)),
       'refined_path_derivative_energy_upper':str(up),'uniform_residual_parameter_derivative_upper':str(dd),'true_minus_refined_parameter_derivative_energy_upper':str(der),
       'true_minus_old_parameter_derivative_energy_upper':str(der+F(w['uniform_derivative_difference_energy_upper'])) if 'uniform_derivative_difference_energy_upper' in w else None}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old-branch',type=Path,required=True);p.add_argument('--distance',type=Path,required=True);p.add_argument('--residual',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
