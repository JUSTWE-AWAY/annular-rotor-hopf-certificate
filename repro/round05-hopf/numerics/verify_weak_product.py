"""Exact smaller fixed-primal norm by integration by parts in BOTH terms."""
from pathlib import Path
from fractions import Fraction as F
import argparse, json, math, hashlib

def req(c,s):
    if not c: raise RuntimeError(s)
def root(x,n=15):
    m=10**n;y=x.numerator*m*m;z=x.denominator;j=math.isqrt(y//z);j+=int(j*j*z<y);return F(j,m)
def main(a):
    req(not a.out.exists(),'fresh result');r=json.loads(a.primal.read_text(encoding='utf8'));req(r['classification']=='RIGOROUS_REFINED_COMPLEX_VECTOR_ANGULAR_RADIAL_ACTION_ENVELOPE' and r['which']=='primal','exact angular envelope')
    v=r['bounds']['velocity'];we=F(v['even_weight_upper']);wo=F(v['odd_weight_upper']);ce,co=root(2*we),root(2*wo)
    # |C_e q(w)| <= sqrt(2) || |e| |q| ||_L2 ||w||_V. The two
    # velocity-weight integrals are from the existing radial evaluation
    # bounds for even/odd energy spaces, respectively.
    req(ce**2>=2*we and co**2>=2*wo,'upward exact square-root checks')
    o={**r,'operator_action_upper':str(ce),'weak_product_even_input_action_upper':str(ce),'weak_product_odd_input_action_upper':str(co),
       'parent_envelope_sha256':hashlib.sha256(a.primal.read_bytes()).hexdigest(),'derivation':'double convection integration by parts, symmetric tensor contraction in energy norm'}
    a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print('fixed q even/odd input:',float(ce),float(co))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--primal',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
