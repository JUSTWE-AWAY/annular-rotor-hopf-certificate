"""Exact correlated error propagation for the continuous Hopf cubic sign.

No assertion of harmonic nonresonance or of a nonlinear bifurcation is
made by this scalar gate. It bounds the cubic only at the accepted root.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse, json, math, hashlib

def req(c,s):
    if not c: raise RuntimeError(s)
def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def root(x,n=18):
    m=10**n;y=x.numerator*m*m;z=x.denominator;j=math.isqrt(y//z);j+=int(j*j*z<y);return F(j,m)
def midball(re,im):
    a,b=map(F,re);c,d=map(F,im);req(a<=b and c<=d,'ordered intervals');return ((a+b)/2,(c+d)/2),root(((b-a)/2)**2+((d-c)/2)**2)
def norm(v): return root(v[0]**2+v[1]**2)
def dot(v,w): return v[0]*w[0]+v[1]*w[1]
def enc(row): return {k:str(v) if isinstance(v,F) else v for k,v in row.items()}

def main(a):
    req(not a.out.exists(),'fresh result');w=read(a.witness);hc=read(a.correction);wh=sha(a.witness);ch=sha(a.correction);req(hc['eigen_witness_sha256']==wh,'same correction witness');s=F(w['s']);om=F(w['lambda_imag']);cr=read(a.critical);ct=cr['selected'];req(ct['positive_transversality_gate'] and cr['source_sha256']['witness']==wh,'same accepted critical witness');bh=read(a.base);di=read(a.distance);ma=read(a.mass);iv=read(a.inverse);req(iv['source_sha256']['critical']==sha(a.critical) and bh['new_path_sha256']==di['new_path_sha256']==w['path_sha256'],'same true base and harmonic transfer');Q0=F(iv['true_zero_inverse_upper']);qq={j['harmonic']:j for j in iv['harmonics']};req(qq[2]['gate'],'second harmonic inverse');Q2=F(qq[2]['true_inverse_upper'])
    eq=F(ct['eigenvector_error']);ep=F(ct['adjoint_vector_error']);t=max(abs(F(ct['s_left'])-s),abs(F(ct['s_right'])-s));dw=max(abs(F(ct['omega_left'])-om),abs(F(ct['omega_right'])-om));ub=F(bh['refined_steady_radius'])+t*F(di['new_derivative_energy_upper']);dnu=(F(2,77)-F(1,39))*t;mass=F(ma['mass_full_energy_upper']);
    env=read(a.q_bound);pen=read(a.p_bound);req(env['witness_sha256']==pen['witness_sha256']==wh and 'weak_product_odd_input_action_upper' in env,'same fixed-vector envelopes');Cqe=F(env['weak_product_even_input_action_upper']);Cqo=F(env['weak_product_odd_input_action_upper']);Cp=F(pen['operator_action_upper']);
    sc=read(a.scalar);req(sc['witness_sha256']==wh and sc['correction_sha256']==ch,'same exact cubic seed');G,eG0=midball(sc['cubic_numerator_real_interval'],sc['cubic_numerator_imag_interval']);D,eD0=midball(sc['mass_pair_real_interval'],sc['mass_pair_imag_interval']);
    # The certified Round04 derivative error is relative to its exact
    # rational midpoint Dc. Change to D (the cubic receipt's exact rational
    # midpoint) by their direct complex distance; no new reciprocal bound.
    pair=read(a.pair);req(pair['witness_sha256']==wh and cr['source_sha256']['pair']==sha(a.pair),'same mass derivative witness')
    Dc,dc_rad=midball(pair['derivative_numerator_real_interval'],pair['derivative_numerator_imag_interval']);Ddirect=norm((Dc[0]-D[0],Dc[1]-D[1]));Derror=F(ct['derivative_lambda_error_upper'])+Ddirect
    actions={};r={}
    for p in a.action:
        x=read(p);label=x['action'];req(x['classification']=='RIGOROUS_FIXED_SMOOTH_HOPF_VARIATION_DUAL_ACTION' and x['witness_sha256']==wh and x['correction_sha256']==ch and label not in actions,'fixed action identity');actions[label]=F(x['dual_norm_upper'])
    for p in a.residual:
        x=read(p);label=x['which'];req(x['classification']=='RIGOROUS_CONTINUOUS_EVEN_QUADRATIC_CORRECTION_RESIDUAL_AT_SMOOTH_APPROXIMATE_EIGEN_AND_BASE' and x['witness_sha256']==wh and x['correction_sha256']==ch and x['path_sha256']==w['path_sha256'] and label not in r,'quadratic residual identity');r[label]=(F(x['residual_upper']),F(x['energy_upper']))
    req(set(actions)=={'h11-q','h11-p','h20-qbar','h20-p','qbar-z11','q-z11','q-z20'} and set(r)=={'h11','h20','z11','z20'},'complete actions and residuals');C=F(12);rows=[];total=eG0
    for j,Q,Hh,Zh,force_act,primal_act,adj_act,mult in [(0,Q0,'h11','z11',actions['qbar-z11']+actions['q-z11'],actions['h11-q'],actions['h11-p'],2),(2,Q2,'h20','z20',2*actions['q-z20'],actions['h20-qbar'],actions['h20-p'],1)]:
        rh,H=r[Hh];rz,Z=r[Zh];Delta=F(42,5)*ub+dnu+j*mass*dw
        # Both h11 and h20 right sides have a sum of two first variations
        # and a symmetric bilinear quadratic remainder (irrespective of sign).
        dh=Q*(rh+2*Cqo*eq+C*eq**2+Delta*H)
        # Use a paired approximate adjoint response BEFORE any norm of the
        # unknown h correction. The last factor only multiplies its defect.
        adj=Z*rh+eq*force_act+C*Z*eq**2+Z*Delta*H+(rz+Delta*Z)*dh
        fixed=ep*primal_act+eq*adj_act+C*H*eq*ep
        cross=(Cqe*ep+Cp*eq+C*eq*ep)*dh
        row={'harmonic':j,'inverse_upper':Q,'operator_change_upper':Delta,'h_error_upper':dh,'fixed_action_correction_upper':adj,'fixed_h_functional_change_upper':fixed,'joint_h_and_eigenvector_change_upper':cross,'scalar_error_upper':adj+fixed+cross,'multiplicity':mult}
        rows.append(row);total+=mult*(adj+fixed+cross)
    val=dot(G,D);margin=-val;req(margin>0,'negative approximate scalar midpoint');err=norm(D)*total+norm(G)*Derror+total*Derror;gate=err<margin;absDlo=norm(D)-F(1,10**18)-Derror;absDhi=norm(D)+Derror;req(absDlo>0,'physical normalizing denominator nonzero')
    wlo=F(ct['omega_left']);whi=F(ct['omega_right']);req(wlo>0,'positive frequency');lo=(val-err)/(2*wlo*absDlo**2);hi=(val+err)/(2*(whi*absDhi**2 if val+err<0 else wlo*absDlo**2));out={'classification':'RIGOROUS_NEGATIVE_CONTINUOUS_CUBIC_AT_CERTIFIED_CROSSING' if gate else 'CONTINUOUS_CUBIC_SIGN_GATE_NOT_CLOSED','source_sha256':{k:sha(getattr(a,k)) for k in ('witness','correction','critical','base','distance','mass','inverse','q_bound','p_bound','scalar','pair')},'residual_sha256':[sha(p) for p in a.residual],'action_sha256':[sha(p) for p in a.action],
         'base_energy_difference_upper':str(ub),'primal_eigenvector_error_upper':str(eq),'adjoint_eigenvector_error_upper':str(ep),'cubic_center_real':str(G[0]),'cubic_center_imag':str(G[1]),'D_center_real':str(D[0]),'D_center_imag':str(D[1]),'cubic_error_upper':str(total),'D_error_upper':str(Derror),'negative_center_product_margin':str(margin),'product_error_upper':str(err),'strict_sign_gate':gate,'coefficient_interval':[str(lo),str(hi)],'display':{'coefficient':[float(lo),float(hi)],'product_margin':float(margin),'product_error':float(err),'cubic_error':float(total),'D_error':float(Derror),'eigen_errors':[float(eq),float(ep)]},'correlated_rows':[enc(row) for row in rows]}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out['classification'],out['display']);print([{k:float(v) if isinstance(v,F) else v for k,v in x.items()} for x in rows]);

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('witness','correction','critical','base','distance','mass','inverse','q-bound','p-bound','scalar','pair','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--action',type=Path,nargs=7,required=True);p.add_argument('--residual',type=Path,nargs=4,required=True);main(p.parse_args())
