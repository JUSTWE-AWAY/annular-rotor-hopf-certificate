"""Strict local parameter sensitivities of the SAME continuous simple pair."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,hashlib

def req(c,s):
    if not c:raise RuntimeError(s)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def root(x,k=18):
    n=10**k;y=x.numerator*n*n;z=x.denominator;t=math.isqrt(y//z);t+=int(t*t*z<y);return F(t,n)
def norm(z):return root(z[0]**2+z[1]**2)
def div(z,w):
    x,y=z;u,v=w;t=u*u+v*v;req(t>0,'nonzero pairing center');return ((x*u+y*v)/t,(y*u-x*v)/t)
def iquot(x,y):
    req(y[0]*y[1]>0,'nonzero interval denominator');z=[a/b for a in x for b in y];return min(z),max(z)
def iprod(x,y):
    z=[a*b for a in x for b in y];return min(z),max(z)
def opp(x):return -x[1],-x[0]
def enc(x):return [str(y) for y in x]
def nu(s):return F(2,77)*(1-s)+s*F(1,39)

def main(a):
    req(not a.out.exists(),'fresh result');w=read(a.witness);c=read(a.critical);r=c['selected'];pair=read(a.pair);wh=sha(a.witness);req(c['source_sha256']['witness']==pair['witness_sha256']==wh and c['source_sha256']['pair']==sha(a.pair) and r['positive_transversality_gate'],'same continuous crossing');B=1<<w['coefficient_bits'];etaq=tuple(F(x,B) for x in w['primal'][0][0]);etap=tuple(F(x,B) for x in w['adjoint'][0][0]);T=(etaq[0]*etap[0]+etaq[1]*etap[1],etaq[1]*etap[0]-etaq[0]*etap[1]);req(T==(F(pair['trace_pair_real']),F(pair['trace_pair_imag'])),'independent exact trace-pair identity');
    # ||eta||^2=63/(256 pi); .28^2 is larger using pi>3.14.
    H=F(7,25);req(H*H*256*F(157,50)>63,'trace norm upper');eq=H*F(r['eigenvector_error']);ep=H*F(r['adjoint_vector_error']);aq=norm(etaq);ap=norm(etap);loq=max(F(0),aq-F(1,10**18)-eq);lop=max(F(0),ap-F(1,10**18)-ep);Et=ap*eq+aq*ep+eq*ep
    Dr,Di=map(F,pair['derivative_numerator_real_interval']),map(F,pair['derivative_numerator_imag_interval']);D=(sum(Dr)/2,sum(Di)/2);Dlo=norm(D)-F(1,10**18);Ed=F(r['derivative_lambda_error_upper']);req(Dlo>Ed,'nonzero true D');z=div(T,D);Ez=(Et+norm(z)*Ed)/(Dlo-Ed);R=(z[0]-Ez,z[0]+Ez);J=(z[1]-Ez,z[1]+Ez);wI=(F(r['omega_left']),F(r['omega_right']));req(wI[0]>0,'positive crossing frequency');dc=opp(R);dk=opp(iquot(J,wI));dI=iprod(J,wI)
    # d(Re lambda)/dRe, using Re=2/nu(s), at the same root.
    sl,sr=F(r['s_left']),F(r['s_right']);a0=F(c['approximate_slope_real']);er=F(r['slope_error_upper']);v=F(2,77)-F(1,39);bRe=(2*v/nu(sl)**2,2*v/nu(sr)**2);slope=iquot((a0-er,a0+er),bRe);req(slope[0]>0,'strict transverse derivative');dRec=opp(iquot(dc,slope));dRek=opp(iquot(dk,slope));dReI=opp(iquot(dI,slope));ok=loq>0 and dc[0]>0 and dk[1]<0 and dI[0]>0
    o={'classification':'RIGOROUS_LOCAL_ROTOR_PARTICIPATION_AND_THREE_SIGNED_THRESHOLD_SENSITIVITIES' if ok else 'ROTOR_SENSITIVITY_OUTWARD_INTERVALS_SIGN_NOT_ALL_CLOSED','sources':{'witness':wh,'critical':sha(a.critical),'pair':sha(a.pair)},'eta_primal_abs_lower':str(loq),'eta_adjoint_abs_lower':str(lop),'eta_primal_abs_upper':str(aq+eq),'eta_adjoint_abs_upper':str(ap+ep),'trace_pair_error':str(Et),'ratio_error':str(Ez),'ratio_real_interval':enc(R),'ratio_imag_interval':enc(J),'growth_Re_slope':enc(slope),'growth_c':enc(dc),'growth_k':enc(dk),'growth_I':enc(dI),'critical_Re_c':enc(dRec),'critical_Re_k':enc(dRek),'critical_Re_I':enc(dReI),'strict_all_signs':ok,'display':{'eta_q':[float(loq),float(aq+eq)],'growth_Re_slope':list(map(float,slope)),'growth_c':list(map(float,dc)),'growth_k':list(map(float,dk)),'growth_I':list(map(float,dI)),'critical_Re_c':list(map(float,dRec)),'critical_Re_k':list(map(float,dRek)),'critical_Re_I':list(map(float,dReI))}}
    a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print(o['classification'],o['display'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('witness','critical','pair','out'):p.add_argument('--'+n,type=Path,required=True)
    main(p.parse_args())
