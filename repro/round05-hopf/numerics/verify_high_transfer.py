"""Transfer all-high original resolvents to the actual critical rectangle."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,hashlib,math
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def req(c,s):
    if not c:raise RuntimeError(s)
def main(a):
    req(not a.out.exists(),'fresh result');cr=read(a.critical);r=cr['selected'];req(r['positive_transversality_gate'],'continuous critical root');old=read(a.base_old);bh=read(a.base);di=read(a.distance);req(bh['new_path_sha256']==di['new_path_sha256'],'same branch');sl,sr,wl=map(F,(r['s_left'],r['s_right'],r['omega_left']));dt=F(2,77)-F(1,39);Uprime=F(di['new_derivative_energy_upper'])+F(bh['true_minus_refined_parameter_derivative_energy_upper']);u0=F(old['true_to_old_energy_upper']);out={'classification':'RIGOROUS_TRANSFER_OF_UNMODIFIED_ALL_HIGH_FREQUENCY_RESOLVENTS_TO_TRUE_CRITICAL_POINT','sources':{k:digest(getattr(a,k)) for k in ('critical','base','base_old','distance')},'rows':[]}
    for f in a.high:
        h=read(f);z=h['scalar'];req(z['classification']=='CONTINUOUS_UNMODIFIED_ALL_HIGH_FREQUENCIES_INVERSE_AT_APPROXIMATE_BASE','accepted all-high inverse');s=F(h['s']);t=max(abs(s-sl),abs(s-sr));du=u0+t*Uprime;odd=h['odd'];N=F(z['inverse_ceiling']);d=(F(12) if odd else F(42,5))*du+dt*t;defect=N*d;req(defect<1,'strict true-base high-frequency Neumann transfer');om=F(h['omega_lower']);start=1
        while start*wl<om or bool(start%2)!=odd:start+=1
        row={'odd':odd,'source_sha256':digest(f),'frequency_lower':str(om),'first_covered_harmonic':start,'approximate_inverse_ceiling':str(N),'defect_upper':str(defect),'true_uniform_inverse_ceiling':math.ceil(N/(1-defect))};out['rows'].append(row);print('high',row['first_covered_harmonic'],row['true_uniform_inverse_ceiling'],float(defect),flush=True)
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('critical','base','base-old','distance','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--high',type=Path,nargs=2,required=True);main(p.parse_args())
