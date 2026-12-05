"""Independent exact outward audit and containment of the refined root."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,hashlib
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def req(c,s):
    if not c:raise RuntimeError(s)
def main(a):
    req(not a.out.exists(),'fresh output');x=read(a.old);y=read(a.new);r=y['selected'];z=x['selected'];req(r['positive_transversality_gate'] and z['positive_transversality_gate'],'two accepted roots');sc0,w0,b0=map(F,(x['s_center'],x['omega_center'],x['approximate_slope_imag']));sc1,w1,b1=map(F,(y['s_center'],y['omega_center'],y['approximate_slope_imag']));h1,k1=F(r['h']),F(r['k']);h0,k0=F(z['h']),F(z['k']);ss=abs(sc1-sc0)+h1;vv=abs(w1-w0-b0*(sc1-sc0))+abs(b1-b0)*h1+k1;req(ss<h0 and vv<k0,'strict refined rectangle containment');sl,sr=map(F,y['Re_interval']);wl,wr=map(F,(r['omega_left'],r['omega_right']));req(F('77.5633213')<sl<sr<F('77.5633414') and F('.6133288014')<wl<wr<F('.6133288555'),'decimal open interval');e,m=map(F,(r['scalar_contour_error_upper'],r['linear_boundary_lower']));req(e<F(3074,10**13)<F(3408,10**13)<m,'outward degree constants');req(F(r['eigenvector_error'])<F(35,10**6) and F(r['adjoint_vector_error'])<F(68,10**6),'eigenvector error');req(F(r['slope_real_lower'])>F(1479,10**6),'positive refined s-slope');uq=read(a.uniqueness);req(uq['critical_sha256']==sha(a.new) and F(uq['uniform_jacobian_error_operator_upper'])<F(6,1000),'uniform injectivity');o={'classification':'INDEPENDENT_EXACT_REFINED_CRITICAL_RECTANGLE_AUDIT_PASS','coarse':sha(a.old),'refined':sha(a.new),'unique':sha(a.uniqueness),'refined_inside_coarse':True,'same_root_by_coarse_uniqueness':True,'Re_open':['77.5633213','77.5633414'],'omega_open':['.6133288014','.6133288555'],'degree_error_upper':'3074/10000000000000','degree_boundary_lower':'3408/10000000000000','primal_energy_error_upper':'35/1000000','adjoint_energy_error_upper':'68/1000000','s_slope_lower':'1479/1000000','jacobian_error_upper':'6/1000'};a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print(o['classification'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('old','new','uniqueness','out'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
