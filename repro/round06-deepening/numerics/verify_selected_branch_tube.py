"""Uniform true selected eigenbranch and exclusion of repeated crossing in a tube."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,hashlib,math
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'))
from verify_critical_box import constants,req,nu,absq,abslo,root,sha

def calc(v,h,r):
    s0=v['s0'];lam=v['lam'];a,b=v['al'],v['be'];sl,sr=s0-h,s0+h;l=v['dabs'];dz=l*h+r;reg=v['reg'];remax=abs(lam[0])+a*h+r;imrange=(lam[1]-abs(b)*h-r,lam[1]+abs(b)*h+r);minz=imrange[0];maxz=absq((remax,imrange[1]));
    if not (F(reg['s_interval'][0])<=sl<=sr<=F(reg['s_interval'][1]) and remax<=F(reg['lambda_real_abs_upper']) and F(reg['lambda_imag_center'])-F(reg['lambda_imag_radius'])<=imrange[0]<=imrange[1]<=F(reg['lambda_imag_center'])+F(reg['lambda_imag_radius'])):return None
    M=F(reg['true_stabilized_inverse_ceiling']);ks=F(5,4);cq,cp=v['cq'],v['cp'];eb=v['er'];k2=v['k2'];lamlo=abslo(lam);lamhi=absq(lam);Lq=v['m0']+ks*v['h0']/(lamlo*minz);Lp=v['m1']+ks*v['h1']/(lamlo*minz)
    def rr(d):return (v['eps0']+cq*eb+h*v['ps0']+cq*k2*h*h/2+Lq*d,v['eps1']+cp*eb+h*v['ps1']+cp*k2*h*h/2+Lp*d)
    Rq,Rp=rr(dz);E=v['f0']+v['Cpair']*eb+v['ne']*h+v['de']*dz+v['Cpair']*k2*h*h/2+ks*v['hh']*dz*dz/(minz*lamlo*lamlo)+M*Rq*Rp;margin=v['Dlo']*r;rouche=E<margin
    # At a possible purely imaginary zero use its smaller complex distance.
    dz0=root(lam[0]**2+(abs(b)*h+r)**2);Rq,Rp=rr(dz0);eq,ep=M*Rq,M*Rp;Aq=v['m0']+ks*v['h0']/(minz*minz);Ap=v['m1']+ks*v['h1']/(minz*minz);An=v['Mfull']+ks*F(4,25)/(minz*minz)
    ED=v['de']+ks*v['hh']*dz0*(imrange[1]+lamhi)/(minz*minz*lamlo*lamlo)+ep*Aq+eq*Ap+ep*eq*An;eprime=v['ed']+k2*h;Sq=v['ps0']+cq*eprime;Sp=v['ps1']+cp*eprime;Sn=F(2,77)-F(1,39)+12*(v['ph']+v['ed']);EN=v['ne']+v['Cpair']*eprime+ep*Sq+eq*Sp+ep*eq*Sn
    er=(EN+l*ED)/(v['Dlo']-ED) if ED<v['Dlo'] else None;signends=(a*h>r+abs(lam[0]));cross=er is not None and er<a
    return {'h':h,'radius':r,'s_left':sl,'s_right':sr,'Re_left':2/nu(sl),'Re_right':2/nu(sr),'tube_scalar_error':E,'rouche_boundary_lower':margin,'rouche_gate':rouche,'endpoint_growth_sign_gate':signends,'all_imaginary_zeros_positive_slope_gate':cross,'slope_error_upper':er,'slope_lower':a-er if er is not None else None}

def main(a):
    req(not a.out.exists(),'fresh output');v=constants(a);rows=[]
    for j in range(1,61):
        h=F(j,1000)
        for k in range(1,81):
            r=F(k,1000000);z=calc(v,h,r)
            if z is not None:rows.append(z)
    good=[x for x in rows if x['rouche_gate'] and x['endpoint_growth_sign_gate'] and x['all_imaginary_zeros_positive_slope_gate']];best=max(good,key=lambda z:(z['h'],z['rouche_boundary_lower']-z['tube_scalar_error'])) if good else min(rows,key=lambda z:z['tube_scalar_error']/z['rouche_boundary_lower']);out={'classification':'RIGOROUS_UNIQUE_SELECTED_CONTINUOUS_EIGENBRANCH_AND_ONLY_ONE_IMAGINARY_CROSSING_IN_TUBE' if good else 'SELECTED_EIGENBRANCH_TUBE_GATE_FAILED','selected':{k:str(x) if isinstance(x,F) else x for k,x in best.items()},'display':{k:float(x) if isinstance(x,F) else x for k,x in best.items()},'tested_candidates':len(rows),'passed':len(good),'source_sha256':{k:sha(getattr(a,k)) for k in ('witness','pair','sens','primal','adjoint','actions','par_primal','par_adjoint','base','base_old','curvature','distance','mass','inv','region','mixed','q_envelope','p_envelope') if getattr(a,k) is not None}};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out['classification'],out['display'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('witness','pair','sens','primal','adjoint','actions','par-primal','par-adjoint','base','base-old','curvature','distance','mass','inv','region','mixed','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--cores',type=Path,nargs=5,required=True);p.add_argument('--deriv',type=Path,nargs=4,required=True);p.add_argument('--base-relative',choices=['old','new'],required=True);p.add_argument('--q-envelope',type=Path);p.add_argument('--p-envelope',type=Path);main(p.parse_args())
