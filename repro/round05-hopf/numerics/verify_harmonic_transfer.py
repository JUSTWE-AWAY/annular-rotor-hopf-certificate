"""Transfer original EVEN harmonic inverses to the true continuous critical box."""
from pathlib import Path
from fractions import Fraction as F
import argparse, json, hashlib, math

def read(p): return json.loads(p.read_text(encoding='utf8'))
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def req(c,s):
    if not c: raise RuntimeError(s)

def main(a):
    req(not a.out.exists(),'fresh output');cr=read(a.critical);c=cr['selected'];req(c['positive_transversality_gate'],'accepted continuous critical box');bh=read(a.base);old=read(a.base_old);dis=read(a.distance);ma=read(a.mass);slo,shi=map(F,(c['s_left'],c['s_right']));wlo,whi=map(F,(c['omega_left'],c['omega_right']));M=F(ma['mass_full_energy_upper'])
    req(F(bh['s_interval'][0])<=slo<=shi<=F(bh['s_interval'][1]),'in true steady branch');req(F(old['s_interval'][0])<=slo<=shi<=F(old['s_interval'][1]),'in old bound');req(dis['new_path_sha256']==bh['new_path_sha256'],'ultra derivative matches')
    # Difference from the exact M160 anchor U160(s0) is bounded by the
    # true-to-M160 energy difference at s0 plus the true-via-ultra derivative
    # and a difference of two ultra approximation errors. More tightly,
    # compare via the true derivative directly; that requires no 2e error.
    v=F(2,77)-F(1,39);ph=F(dis['new_derivative_energy_upper'])+F(bh['true_minus_refined_parameter_derivative_energy_upper']);u0=F(old['true_to_old_energy_upper']);N0=F(bh['true_even_derivative_inverse_upper'])
    out={'classification':'RIGOROUS_TRUE_STEADY_EVEN_ZERO_AND_HARMONIC_RESOLVENT_TRANSFER','source_sha256':{k:digest(getattr(a,k)) for k in ('critical','base','base_old','distance','mass')},'true_zero_inverse_upper':str(N0),'true_derivative_upper':str(ph),'harmonics':[]}
    for harmonic,p in zip(a.index,a.anchor):
        h=read(p);a0=h['scalar'];req(a0['classification'] in ('CONTINUOUS_UNMODIFIED_EVEN_HARMONIC_INVERSE_AT_APPROXIMATE_BASE','CONTINUOUS_UNMODIFIED_HARMONIC_INVERSE_AT_APPROXIMATE_BASE'),'not an original invertibility receipt');odd=h.get('odd',False);s0=F(h['s']);omega=F(h['omega']);req(F(bh['s_interval'][0])<=s0<=F(bh['s_interval'][1]),'anchor in true branch');t=max(abs(slo-s0),abs(shi-s0));dw=max(abs(harmonic*wlo-omega),abs(harmonic*whi-omega));du=u0+ph*t;delta=(F(12) if odd else F(42,5))*du+v*t+M*dw+(F(5,4)*F(4,25)*dw/(omega*harmonic*wlo) if odd else F(0));N=F(a0['inverse_ceiling']);defect=N*delta
        row={'harmonic':harmonic,'odd':odd,'anchor_sha256':digest(p),'anchor_parameter':str(s0),'anchor_frequency':str(omega),'parameter_distance_upper':str(t),'frequency_distance_upper':str(dw),'base_energy_distance_upper':str(du),'operator_perturbation_upper':str(delta),'anchor_original_inverse_upper':str(N),'neumann_defect_upper':str(defect),'gate':defect<1}
        if defect<1: row['true_inverse_upper']=str(N/(1-defect));row['true_inverse_ceiling']=math.ceil(N/(1-defect))
        print('harmonic',harmonic,'defect',float(defect),'true inverse',row.get('true_inverse_ceiling'),flush=True);out['harmonics'].append(row)
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('critical','base','base-old','distance','mass','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--index',type=int,nargs='+',required=True);p.add_argument('--anchor',type=Path,nargs='+',required=True);a=p.parse_args();req(len(a.index)==len(a.anchor) and len(set(a.index))==len(a.index) and min(a.index)>0,'harmonic indices');main(a)
