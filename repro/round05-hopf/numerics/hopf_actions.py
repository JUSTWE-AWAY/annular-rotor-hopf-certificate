"""Exact fixed-vector actions for correlated Lyapunov error propagation."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'))
from path_rational import digest,req,log8_interval,norm_for_mode,ceil_sqrt,ceil_frac,add,scale
from global_eigen_residual import trial,convection,mean_norm,pi_bounds,interval_mul,absupper
from verify_base_residual import unpack_signed,integral_poly,dict_conv,polynomial_interval
from hopf_residual import htrial,pack_pair,combine

def neg_rows(a):return [[scale(x,-1) for x in row] for row in a]
def conjugate(a):return [a[0],neg_rows(a[1])]

def odd_adjoint_to_even_trial(base,q):
    # Base is already conjugated if used for complex operator adjoint.
    b,v,L,bits=pack_pair(base,q);ar=[0]*(len(base)+len(q)-1);at=ar.copy();_,V,_,Vt=b[0]
    for n in range(1,len(v)):
        R,T,Rt,Tt=v[n];ar[n]+=-2*(n*V*R+(V+Vt)*T);at[n]+=-2*(n*V*T+2*V*R)
    for k in range(1,len(b)):
        U,V,Ut,Vt=b[k]
        for n in range(1,len(v)):
            R,T,Rt,Tt=v[n];A=-U*Rt+Ut*R;B=n*V*R+(V+Vt)*T;C=U*Tt-(k*V+U)*T;D=n*V*T+(k*U+2*V)*R
            ar[k+n]+=A-B;at[k+n]+=-C-D
            if k!=n:
                m=abs(k-n);ar[m]+=(1 if k>n else -1)*A-(1 if n>k else -1)*B;at[m]+=C-D
            else:at[0]+=C-D
    return [(unpack_signed(x,bits,L),unpack_signed(y,bits,L)) for x,y in zip(ar,at)]

def complex_bilin(b,q,f):
    a=f(b[0],q[0]);c=f(b[1],q[1]);r=combine(a,c,-1);a=f(b[0],q[1]);c=f(b[1],q[0]);i=combine(a,c,1);return r,i

def norm_odd(force,D,lo,hi,pilo,pihi):
    z=F(0);lift=[]
    for part in (0,1):
        for m,(a,b) in enumerate(force[part]):
            f=[m*x+(j-2)*y if m else y for j,(x,y) in enumerate(zip(a,b))]
            if m:
                _,u,_=norm_for_mode(m,f,D,lo,hi);z+=pihi*u
            else:
                z+=2*pihi*mean_norm(f,D,lo,hi);p={i-1:F(v,D) for i,v in enumerate(f) if v};s=integral_poly(dict_conv(p,{-1:F(-64,63),1:F(1,63)}),0);lift.append(interval_mul((2*pilo,2*pihi),polynomial_interval(s,lo,hi)))
    z+=(absupper(lift[0])**2+absupper(lift[1])**2)/(F(256,63)*pilo);return ceil_sqrt(z,15)

def test_adjoint():
    from verify_angular_identities import ip,cos,sin
    from global_eigen_residual import velocities
    q=[([0]*4,[1,-2,1,3],[0]*4,[-1,0,1,6]),velocities([1,2,-1,3],1),velocities([-2,1,3,-1],2)]
    p=[([0]*4,[0]*4,[0]*4,[0]*4),velocities([2,3,-1,1],1),velocities([-3,1,2,1],2)];rows=odd_adjoint_to_even_trial(q,p)
    def amp(row,r):return [sum(F(v)*r**(i-1) for i,v in enumerate(a)) for a in row]
    for r in (F(1),F(3,2),F(2)):
        for m,(a,b) in enumerate(rows):
            x=y=F(0)
            for k,u in enumerate(q):
                U,V,Ut,Vt=amp(u,r);ck,sk=cos(k),sin(k)
                for n,v in enumerate(p[1:],1):
                    R,T,Rt,Tt=amp(v,r);cn,sn=cos(n),sin(n)
                    x+=(-U*Rt+Ut*R)*ip(sk,cn,sin(m))-(n*V*R+(V+Vt)*T)*ip(ck,sn,sin(m))
                    y+=(U*Tt-(k*V+U)*T)*ip(sk,sn,cos(m))-(n*V*T+(k*U+2*V)*R)*ip(ck,cn,cos(m))
            if m==0:y/=2 # mean Fourier amplitude has twice the angular norm
            z=(sum(F(v)*r**(j-2) for j,v in enumerate(a)),sum(F(v)*r**(j-2) for j,v in enumerate(b)))
            req(z==(x,y),'independent exact odd-base adjoint Laurent check')

def main(a):
    req(not a.out.exists(),'fresh output');test_adjoint();t0=time.perf_counter();w=json.loads(a.witness.read_text(encoding='utf8'));c=json.loads(a.corrections.read_text(encoding='utf8'));req(c['eigen_witness_sha256']==digest(a.witness),'same refined seeds');q,Dq,_,_=trial(w,'primal');p,Dp,_,_=trial(w,'adjoint');req(Dq==Dp,'same eigen denominator');qc=conjugate(q);lab=a.action
    if lab.startswith('h'):
        hname='h11' if lab.startswith('h11') else 'h20';h,Dh,_=htrial(c,hname);adj=lab.endswith('p');vv=p if adj else (q if hname=='h11' else qc);base=conjugate(h) if adj else h
        f=lambda a0,b0:convection(a0[1:],b0,'adjoint' if adj else 'primal')[0];force=complex_bilin(base,vv,f);den=2*Dh*Dq
    else:
        zname='z11' if 'z11' in lab else 'z20';z,Dz,_=htrial(c,zname);base=q if lab.startswith('qbar') else qc;force=complex_bilin(base,z,odd_adjoint_to_even_trial);den=2*Dq*Dz
    lo,hi=log8_interval(a.log_bits);pilo,pihi=pi_bounds();n=norm_odd(force,den,lo,hi,pilo,pihi)
    out={'classification':'RIGOROUS_FIXED_SMOOTH_HOPF_VARIATION_DUAL_ACTION','action':lab,'s':w['s'],'witness_sha256':digest(a.witness),'correction_sha256':digest(a.corrections),'dual_norm_upper':str(n),'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS Hopf action',lab,n,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--witness',type=Path,required=True);p.add_argument('--corrections',type=Path,required=True);p.add_argument('--action',choices=['h11-q','h11-p','h20-qbar','h20-p','qbar-z11','q-z11','q-z20'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--log-bits',type=int,default=3400);main(p.parse_args())
