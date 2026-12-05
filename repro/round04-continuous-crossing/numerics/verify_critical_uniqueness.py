"""Uniform Jacobian contraction on an already accepted critical rectangle."""
from pathlib import Path
from fractions import Fraction as F
import argparse, hashlib, json

def read(p): return json.loads(p.read_text(encoding='utf8'))
def req(c,s):
    if not c: raise RuntimeError(s)

def main(a):
    req(not a.out.exists(),'fresh output');d=read(a.critical);r=d['selected'];req(r['positive_transversality_gate'],'accepted continuous crossing')
    al=F(d['approximate_slope_real']);be=abs(F(d['approximate_slope_imag']));D=F(d['lambda_derivative_center_abs_lower']);En=F(r['derivative_parameter_error_upper']);Ed=F(r['derivative_lambda_error_upper'])
    req(al>0 and D>0,'positive affine scales')
    # Coordinates (u,w) with i*alpha*w and beta*u added to the frequency.
    # The normalized real two-dimensional Jacobian differs from diag(-1,1)
    # by columns with Euclidean lengths <= c0,c1 on the WHOLE rectangle.
    c0=(En+be*Ed)/(al*D);c1=Ed/D;L=c0+c1
    req(L<1,'strict contraction / injectivity of the physical scalar')
    z={'classification':'RIGOROUS_UNIQUE_ZERO_OF_TRUE_ODD_CHARACTERISTIC_IN_CERTIFIED_RECTANGLE','critical_sha256':hashlib.sha256(a.critical.read_bytes()).hexdigest(),
       'uniform_jacobian_error_column_0_upper':str(c0),'uniform_jacobian_error_column_1_upper':str(c1),'uniform_jacobian_error_operator_upper':str(L),'strict_injectivity_margin':str(1-L),'display':[float(c0),float(c1),float(L)]}
    a.out.write_text(json.dumps(z,indent=2)+'\n',encoding='utf8');print(z['classification'],z['display'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--critical',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
