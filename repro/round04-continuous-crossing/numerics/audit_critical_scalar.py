"""Independent final rational gate and simple outward display audit."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,hashlib,math

def req(c,s):
    if not c:raise RuntimeError(s)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(a):
    req(not a.out.exists(),'fresh audit');d=json.loads(a.input.read_text(encoding='utf8'));req(d['classification']=='RIGOROUS_LOCAL_SIMPLE_TRANSVERSE_CONTINUOUS_ODD_OSCILLATORY_SPECTRAL_CROSSING','closed gate');v=d['selected'];x={k:F(t) for k,t in v.items() if isinstance(t,str)}
    # No use of the original critical checker or its square-root routine.
    E=x['scalar_contour_error_upper'];m=x['linear_boundary_lower'];D=F(d['lambda_derivative_center_abs_lower']);ED=x['derivative_lambda_error_upper'];EN=x['derivative_parameter_error_upper'];al=F(d['approximate_slope_real']);be=F(d['approximate_slope_imag'])
    req(E<F(2131,10**11)<F(3408,10**11)<m,'strict degree margin outward ceilings')
    req(D>F(229,10000) and ED<F(131,100000) and EN<F(74,10**7) and al>F(1486,10**6) and al*al+be*be<F(2,1000)**2,'strict derivative outward bounds')
    err=(F(74,10**7)+F(2,1000)*F(131,100000))/(F(229,10000)-F(131,100000));req(err<F(47,100000),'independent ratio error')
    req(F(1486,10**6)-F(47,100000)>F(1,1000)*F(3042,3003),'Re slope exceeds 1/1000')
    req(4*(x['test_a']-x['test_c'])*(x['test_b']-x['test_c'])>x['test_g']**2 and x['local_inverse']>=1,'local determinant gate')
    re=list(map(F,d['Re_interval']));s=[x['s_left'],x['s_right']];rr=[2/((1-z)*F(2,77)+z/39) for z in s];req(rr==re,'exact parameter mapping')
    req(F(775623,10000)<re[0]<re[1]<F(775644,10000),'simple strict Re display')
    req(F(61332612,10**8)<x['omega_left']<x['omega_right']<F(61333153,10**8),'simple strict omega display')
    o={'classification':'INDEPENDENT_EXACT_CRITICAL_SCALAR_AUDIT_PASS','source_sha256':sha(a.input),'simple_open_Re_interval':['775623/10000','193911/2500'],
       'simple_open_frequency_interval':['15333153/25000000','61333153/100000000'],'strict_real_slope_wrt_Re_lower':'1/1000',
       'degree_error_upper':'2131/100000000000','degree_boundary_lower':'3408/100000000000','derivative_ratio_error_upper':'47/100000'}
    a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print(o)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
