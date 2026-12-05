"""Exact local Reynolds derivative with respect to squared modal amplitude."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,hashlib
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def req(c,s):
    if not c:raise RuntimeError(s)
def nu(s):return (1-s)*F(2,77)+s*F(1,39)
def main(a):
    req(not a.out.exists(),'fresh output');c=read(a.critical);r=c['selected'];g=read(a.cubic);h=read(a.hopf);req(h['sources']['critical']==sha(a.critical) and h['sources']['cubic']==sha(a.cubic) and g['strict_sign_gate'],'same closed Hopf gate');s0,s1=map(F,(r['s_left'],r['s_right']));w0,w1=map(F,(r['omega_left'],r['omega_right']));alpha=F(c['approximate_slope_real']);err=F(r['slope_error_upper']);v=F(2,77)-F(1,39);slo=(alpha-err)/(2*v/nu(s1)**2);shi=(alpha+err)/(2*v/nu(s0)**2);l0,l1=map(F,g['coefficient_interval']);req(l1<0 and slo>0,'negative cubic and positive slope');d0=-w0*l1/shi;d1=-w1*l0/slo;req(F(83,100)<d0<d1<F(108,100),'safe open normal-form curvature bound');o={'classification':'RIGOROUS_POSITIVE_REYNOLDS_CURVATURE_OF_NONLINEAR_PERIODIC_BRANCH','sources':{'critical':sha(a.critical),'cubic':sha(a.cubic),'hopf':sha(a.hopf)},'normalization':'primal energy witness scaled by the fixed rank functional, rho=|z|^2 in fundamental Fourier mode','exact_lower':str(d0),'exact_upper':str(d1),'display':[float(d0),float(d1)],'open_interval':['0.83','1.08']};a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print(o['classification'],o['display'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('critical','cubic','hopf','out'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
