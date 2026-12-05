"""Exact real two-dimensional zero degree and transversality gate.

Uses the rank-one characteristic at the TRUE continuous equilibrium,
not the finite Galerkin root. The scalar test is an unnormalized
primal/adjoint correction identity, with exact smooth residuals.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,hashlib
from mixed_deviation import root,ceil

def req(c,s):
    if not c:raise RuntimeError(s)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def floor(x,d=18):
    D=10**d;return F((x.numerator*D)//x.denominator,D)
def downroot(x,d=18):return max(F(0),root(x,d)-F(1,10**d))
def midball(re,im):
    a,b=map(F,re);c,d=map(F,im);return ((a+b)/2,(c+d)/2),root(((b-a)/2)**2+((d-c)/2)**2)
def absq(v):return root(v[0]*v[0]+v[1]*v[1])
def abslo(v):return downroot(v[0]*v[0]+v[1]*v[1])
def divneg(n,d):
    a,b=n;c,e=d;z=c*c+e*e;req(z>0,'nonzero derivative center');return (-(a*c+b*e)/z,-(b*c-a*e)/z)
def nu(s):return (1-s)*F(2,77)+s/39
def avg(s,v):return sum(math.comb(4,j)*s**j*(1-s)**(4-j)*v[j] for j in range(5))

def constants(a):
    d=read(a.witness);s0=F(d['s']);lam=(F(d['lambda_real']),F(d['lambda_imag']));p=read(a.pair);se=read(a.sens);r0=read(a.primal);r1=read(a.adjoint);ac=read(a.actions);sp=read(a.par_primal);sa=read(a.par_adjoint)
    hashes={x['witness_sha256'] for x in (p,se,r0,r1,ac,sp,sa)};req(hashes=={sha(a.witness)} and all(F(x['s'])==s0 for x in (p,se,r0,r1,ac,sp,sa)),'same exact smooth pair')
    req(all(x['path_sha256']==d['path_sha256'] for x in (se,r0,r1,sp,sa)),'same exact refined path')
    N,ne=midball(se['parameter_derivative_numerator_real_interval'],se['parameter_derivative_numerator_imag_interval']);D,de=midball(p['derivative_numerator_real_interval'],p['derivative_numerator_imag_interval']);al,be=divneg(N,D);req(al>0,'positive approximate s slope')
    sc=s0-lam[0]/al;wc=lam[1]+be*(sc-s0);Dlo=abslo(D);dabs=absq((al,be));Nabs=absq(N)
    bh=read(a.base);old=read(a.base_old);cur=read(a.curvature);dist=read(a.distance);req(cur['path_sha256']==dist['new_path_sha256']==d['path_sha256'],'curvature and derivative path identity')
    if a.base_relative=='old':er=F(bh['true_to_old_energy_upper']);ed=F(bh['true_minus_old_parameter_derivative_energy_upper'])
    else:er=F(bh['refined_steady_radius']);ed=F(bh['true_minus_refined_parameter_derivative_energy_upper'])
    req(bh['old_path_sha256' if a.base_relative=='old' else 'new_path_sha256']==d['path_sha256'],'true-base energy relative to named path')
    ph=F(dist['new_derivative_energy_upper']);k2=F(cur['second_derivative_energy_upper']);Cpair=F(se['base_sensitivity_dual_upper']);f0=F(se['scalar_residual_abs_upper'])
    q,r=ac['bounds']['primal'],ac['bounds']['adjoint'];m0,m1=F(q['mass_dual_upper']),F(r['mass_dual_upper']);h0,h1=F(q['trace_form_dual_upper']),F(r['trace_form_dual_upper']);cq,cp=F(q['fixed_vector_base_perturbation_constant']),F(r['fixed_vector_base_perturbation_constant'])
    for which,path in (('primal',a.q_envelope),('adjoint',a.p_envelope)):
        if path is None:continue
        z=read(path);req(z['classification']=='RIGOROUS_REFINED_COMPLEX_VECTOR_ANGULAR_RADIAL_ACTION_ENVELOPE' and z['which']==which and z['witness_sha256']==sha(a.witness) and F(z['s'])==s0,'refined fixed-vector envelope identity');C=F(z['operator_action_upper']);req(C>0,'positive action bound')
        if which=='primal':cq=min(cq,C)
        else:cp=min(cp,C)
    hh=absq((F(p['trace_pair_real']),F(p['trace_pair_imag'])));eps0,eps1=F(r0['residual_upper']),F(r1['residual_upper']);ps0,ps1=F(sp['action_dual_upper']),F(sa['action_dual_upper']);mass=read(a.mass);Mfull=F(mass['mass_full_energy_upper']);inv=read(a.inv);reg=read(a.region);req(inv['design_sha256']==reg['design_sha256']==mass['design_sha256']==p['design_sha256'],'same stabilized pencil and anchor');inv_s=F(inv['s'])
    m=read(a.mixed);prod=[F(x['production_upper']) for x in m['rows']];cc=[read(x) for x in a.cores];gg=[read(x) for x in a.deriv];Kdiff=F(277,100);req(all(x['design_sha256']==inv['design_sha256'] for x in cc) and all(F(x['Kdiff_energy_upper'])==Kdiff for x in gg),'same finite cores and correction bound')
    cores=[F(x['core_energy_lower']) for x in cc];gder=max(F(x['odd_mixed_derivative_upper']) for x in gg);old_error=F(old['true_to_old_energy_upper']);anchor=F(inv['omega']);K=F(inv['scalar']['K']);gorig=F(inv['scalar']['g']);gmc=F(reg['mass_cross_upper'])
    return locals()

def trial(v,h):
    # Coordinates u=s-sc, v=omega-wc-beta*u. Both halfwidths give the
    # same lower modulus of the diagonal complex affine map.
    s0=v['s0'];lam=v['lam'];sc=v['sc'];wc=v['wc'];al=v['al'];be=v['be'];k=al*h;sl,sr=sc-h,sc+h;wl=wc-abs(be)*h-k;wu=wc+abs(be)*h+k
    req(wl>0,'positive imaginary box');t=max(abs(sl-s0),abs(sr-s0));dz=root(lam[0]**2+(abs(be)*t+k)**2);lamlo=abslo(lam);lamhi=absq(lam);minz=wl;maxz=wu
    reg=v['reg'];req(F(reg['s_interval'][0])<=sl<=sr<=F(reg['s_interval'][1]) and F(reg['lambda_imag_center'])-F(reg['lambda_imag_radius'])<=wl<=wu<=F(reg['lambda_imag_center'])+F(reg['lambda_imag_radius']),'box in common holomorphic resolvent region')
    # A tighter inverse on the imaginary box, using the same fixed map.
    anchor=v['anchor'];dy=max(abs(wl-anchor),abs(wu-anchor));mass=v['mass'];a=floor(min(v['cores'])-dy*F(mass['tested_mass_imag_change_energy_upper'])-F(5,4)*dy/(anchor*minz)*F(mass['tested_trace_form_energy_upper']),12)
    b=floor(nu(sr)-F(2926024177057,338000000000000)-avg(sr,v['prod']),12);ti=max(abs(sl-v['inv_s']),abs(sr-v['inv_s']));g=ceil(v['gorig']+ti*v['gder']+v['Kdiff']*dy*v['gmc'],12)
    cs=[F(j,10**5) for j in range(1,int(min(a,b)*10**5)+1) if 4*(a-F(j,10**5))*(b-F(j,10**5))>=g*g];req(cs,'local imaginary-box test gate');c=max(cs);M0=F(math.ceil(v['K']/c));md=12*M0*v['old_error'];req(md<1,'true base inverse perturbation');M=F(math.ceil(M0/(1-md)))
    kspring=F(5,4);cq,cp=v['cq'],v['cp'];eB=v['er'];k2=v['k2'];
    Lq=v['m0']+kspring*v['h0']/(lamlo*minz);Lp=v['m1']+kspring*v['h1']/(lamlo*minz)
    Rq=v['eps0']+cq*eB+t*v['ps0']+cq*k2*t*t/2+Lq*dz;Rp=v['eps1']+cp*eB+t*v['ps1']+cp*k2*t*t/2+Lp*dz
    E=v['f0']+v['Cpair']*eB+v['ne']*t+v['de']*dz+v['Cpair']*k2*t*t/2+kspring*v['hh']*dz*dz/(minz*lamlo*lamlo)+M*Rq*Rp
    margin=v['Dlo']*min(al*h,k);zero=E<margin
    # At any actual zero in the box, the exact q*/p* are close in energy
    # by the stabilized inverse and the two fixed-vector residuals.
    eq=M*Rq;ep=M*Rp;Aq=v['m0']+kspring*v['h0']/(minz*minz);Ap=v['m1']+kspring*v['h1']/(minz*minz);An=v['Mfull']+kspring*F(4,25)/(minz*minz)
    ED=v['de']+kspring*v['hh']*dz*(maxz+lamhi)/(minz*minz*lamlo*lamlo)+ep*Aq+eq*Ap+ep*eq*An
    eprime=v['ed']+k2*t;Sq=v['ps0']+cq*eprime;Sp=v['ps1']+cp*eprime;Sn=F(2,77)-F(2,78)+12*(v['ph']+v['ed'])
    EN=v['ne']+v['Cpair']*eprime+ep*Sq+eq*Sp+ep*eq*Sn
    slope_error=(EN+v['dabs']*ED)/(v['Dlo']-ED) if ED<v['Dlo'] else None
    cross=zero and slope_error is not None and slope_error<al
    ans={'h':h,'k':k,'s_left':sl,'s_right':sr,'omega_left':wl,'omega_right':wu,'tmax':t,'lambda_center_radius':dz,'local_inverse':M,
         'test_a':a,'test_b':b,'test_g':g,'test_c':c,'inverse_defect':md,'primal_residual_upper':Rq,'adjoint_residual_upper':Rp,'scalar_contour_error_upper':E,'linear_boundary_lower':margin,
         'zero_degree_gate':zero,'eigenvector_error':eq,'adjoint_vector_error':ep,'derivative_lambda_error_upper':ED,'derivative_parameter_error_upper':EN,'slope_error_upper':slope_error,
         'positive_transversality_gate':cross,'slope_real_lower':al-slope_error if slope_error is not None else None}
    return ans

def main(a):
    req(not a.out.exists(),'fresh result');v=constants(a);rows=[]
    for j in range(1,a.h_count+1):
        h=F(j,a.h_scale)
        try:rows.append(trial(v,h))
        except RuntimeError:continue
    good=[x for x in rows if x['positive_transversality_gate']];zero=[x for x in rows if x['zero_degree_gate']]
    # Earliest narrow box with strict gates. Preserve all trials.
    best=good[0] if good else zero[0] if zero else min(rows,key=lambda x:x['scalar_contour_error_upper']/x['linear_boundary_lower'])
    def enc(x):return {k:(str(z) if isinstance(z,F) else z) for k,z in x.items()}
    s0=v['s0'];bc=best;Re=[2/nu(bc['s_left']),2/nu(bc['s_right'])]
    out={'classification':'RIGOROUS_LOCAL_SIMPLE_TRANSVERSE_CONTINUOUS_ODD_OSCILLATORY_SPECTRAL_CROSSING' if good else 'RIGOROUS_IMAGINARY_EIGENVALUE_ZERO_DEGREE_ONLY' if zero else 'CRITICAL_BOX_GATE_NOT_CLOSED',
         's_center':str(v['sc']),'omega_center':str(v['wc']),'approximate_slope_real':str(v['al']),'approximate_slope_imag':str(v['be']),'lambda_derivative_center_abs_lower':str(v['Dlo']),
         'base_error_relative_to_smooth_witness':str(v['er']),'base_derivative_error_relative_to_smooth_witness':str(v['ed']),'selected':enc(bc),'Re_interval':[str(x) for x in Re],
         'Re_display':[float(x) for x in Re],'omega_display':[float(bc['omega_left']),float(bc['omega_right'])],'selected_display':{k:float(z) for k,z in bc.items() if isinstance(z,F)},
         'source_sha256':{k:sha(getattr(a,k)) for k in ('witness','pair','sens','primal','adjoint','actions','par_primal','par_adjoint','base','base_old','curvature','distance','mass','inv','region','mixed','q_envelope','p_envelope') if getattr(a,k) is not None},'trials':[enc(x) for x in rows]}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out['classification'],out['Re_display'],out['omega_display'],out['selected_display'])

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('witness','pair','sens','primal','adjoint','actions','par-primal','par-adjoint','base','base-old','curvature','distance','mass','inv','region','mixed','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--cores',type=Path,nargs=5,required=True);p.add_argument('--deriv',type=Path,nargs=4,required=True);p.add_argument('--base-relative',choices=['old','new'],required=True);p.add_argument('--q-envelope',type=Path);p.add_argument('--p-envelope',type=Path);p.add_argument('--h-scale',type=int,default=1000);p.add_argument('--h-count',type=int,default=40);main(p.parse_args())
