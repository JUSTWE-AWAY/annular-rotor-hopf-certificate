"""Independently audit the finite+infinite harmonic coverage of the Hopf theorem."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,hashlib
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def req(c,s):
    if not c:raise RuntimeError(s)
def main(a):
    req(not a.out.exists(),'fresh output');cr=read(a.critical);rt=cr['selected'];cu=read(a.cubic);fd=read(a.finite);hi=read(a.high);C=sha(a.critical);req(rt['positive_transversality_gate'] and cu['strict_sign_gate'] and cu['source_sha256']['critical']==C and fd['source_sha256']['critical']==C and hi['sources']['critical']==C,'one true critical point and strict cubic gate');f={x['harmonic']:x for x in fd['harmonics']};hh={bool(x['odd']):x for x in hi['rows']};req(set(hh)=={False,True},'both infinite parity tails');maxn=max(x['first_covered_harmonic'] for x in hi['rows']);req(F(fd['true_zero_inverse_upper'])>0 and not f[1]['odd'] and f[1]['gate'],'true even zero and even fundamental inverses');coverage=[]
    for n in range(2,maxn+1):
        h=hh[bool(n%2)]
        if n>=h['first_covered_harmonic']:continue
        req(n in f and f[n]['odd']==bool(n%2) and f[n]['gate'],'no unverified finite alternating harmonic');coverage.append({'n':n,'odd':f[n]['odd'],'inverse_ceiling':f[n]['true_inverse_ceiling']})
    ell=list(map(F,cu['coefficient_interval']));req(ell[0]<ell[1]<0 and F('-0.002584')<ell[0] and ell[1]<F('-0.002027'),'strict outward Lyapunov interval');req(F(cu['product_error_upper'])<F(1754,10**10)<F(14859,10**10)<F(cu['negative_center_product_margin']),'independent strict product gate');allM=max([int(x['inverse_ceiling']) for x in coverage]+[int(x['true_uniform_inverse_ceiling']) for x in hi['rows']]+[-((-F(fd['true_zero_inverse_upper']).numerator)//F(fd['true_zero_inverse_upper']).denominator)]);o={'classification':'ALL_CONTINUOUS_ALTERNATING_HARMONIC_AND_NONDEGENERATE_CUBIC_GATES_PASS','sources':{'critical':C,'cubic':sha(a.cubic),'finite':sha(a.finite),'high':sha(a.high)},'finite_harmonics_covered':coverage,'high_parity_rows':hi['rows'],'uniform_noncritical_graph_energy_inverse_ceiling':allM,'ell1_open':['-0.002584','-0.002027'],'true_full_fundamental_simple_via_even_inverse':True,'time_periodic_implication':'round05-hopf/proof/01-nonlinear-periodic-reduction.md','not_claimed':['absence of other imaginary frequencies outside alternating harmonics','first instability','orbital stability of periodic orbit','end-to-end Lean PDE']};a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print(o['classification'],'uniform energy inverse',allM,'finite coverage',[x['n'] for x in coverage],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('critical','cubic','finite','high','out'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
