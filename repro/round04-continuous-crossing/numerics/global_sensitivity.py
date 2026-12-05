"""Exact scalar residual and base-error functional of smooth eigen witnesses.

For divergence-free q, e -> <p,(e·grad)q+(q·grad)e> is represented by
(grad q)^T conjugate(p) - (q·grad)conjugate(p). Exact polar convolution
and the clamped scalar adjoint ODE give its full even energy-dual norm.
The same force evaluates the approximate-base scalar and its parameter
derivative without a product of unrelated global operator maxima.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
sys.dont_write_bytecode=True
from global_eigen_residual import trial,velocities,pi_bounds,interval_add,interval_mul,interval_const,absupper
from path_rational import bern,at,reconstruct,digest,req,nu,log8_interval,norm_for_mode,ceil_sqrt,ceil_frac,add,scale,conv
from verify_base_residual import pack_signed,unpack_signed,polynomial_interval
from global_pair import complex_pair,derivative_pair,rat_bounds

def force_single(q,p):
    K=len(q)-1;N=len(p)-1;L=len(q[0][0])+len(p[0][0])-1;v=max(abs(x) for rr in q for a in rr for x in a);w=max(abs(x) for rr in p for a in rr for x in a);cap=64*(K+N+1)**3*L*max(1,v)*max(1,w);bits=cap.bit_length()+4;req(cap<1<<(bits-1),'packed absolute cap')
    q=[[pack_signed(a,bits) for a in rr] for rr in q];p=[[pack_signed(a,bits) for a in rr] for rr in p];ar=[0]*(K+N+1);at=[0]*len(ar)
    # q mean and p nonzero
    _,V,_,Vt=q[0]
    for n in range(1,N+1):
        R,T,Rt,Tt=p[n];ar[n]+=2*(n*V*R+(Vt+V)*T);at[n]+=2*(n*V*T+2*V*R)
    for k in range(1,K+1):
        U,V,Ut,Vt=q[k];_,T,_,Tt=p[0];ar[k]+=2*(Vt+V)*T;at[k]+=2*(U*Tt-(k*V+U)*T)
        for n in range(1,N+1):
            R,T,Rt,Tt=p[n];A=Ut*R-U*Rt;B=n*V*R+(Vt+V)*T;C=U*Tt-(k*V+U)*T;D=n*V*T+(k*U+2*V)*R
            ar[k+n]+=-A+B;at[k+n]+=C+D
            if k!=n:
                m=abs(k-n);ar[m]+=A+B;at[m]+=(1 if k>n else -1)*C+(1 if n>k else -1)*D
    return [(unpack_signed(a,bits,L),unpack_signed(b,bits,L)) for a,b in zip(ar,at)]

def combine(a,b,sg):return [(add(x,scale(u,sg)),add(y,scale(v,sg))) for (x,y),(u,v) in zip(a,b)]

def complex_force(q,p):
    a=force_single(q[0],p[0]);b=force_single(q[1],p[1]);re=combine(a,b,1);print('base functional real force constructed',flush=True)
    a=force_single(q[1],p[0]);b=force_single(q[0],p[1]);im=combine(a,b,-1);print('base functional imaginary force constructed',flush=True);return re,im

def integ_coeff(c,offset):
    a=F(0);b=0
    for j,v in enumerate(c):
        e=j+offset
        if not v:continue
        if e==0:b+=v
        else:a+=F(v,e)*(F(8)**e-1)
    return a,b

def dot_force(force,Df,base,Db,lo,hi,pilo,pihi):
    out=[];pv=[velocities(p,m) for m,p in enumerate(base,1)]
    for part in range(2):
        a=F(0);b=0
        for m,(z,w) in enumerate(force[part][1:],1):
            if m>len(pv):break
            U,V,_,_=pv[m-1];p=add(conv(z,U),conv(w,V));u,v=integ_coeff(p,-2);a+=u;b+=v
        x=polynomial_interval([a,F(b)],lo,hi);out.append(interval_mul((pilo,pihi),(x[0]/(Df*Db),x[1]/(Df*Db))))
    return out

def energy_pair(q,p,qs,ps,D,lo,hi,pilo,pihi):
    res=[]
    for pairs in (((0,0,1),(1,1,1)),((1,0,1),(0,1,-1))):
        a=F(0);b=0
        for i,j,sg in pairs:
            for m,(x,y) in enumerate(zip(qs[i],ps[j]),1):
                ax=[2*m*(k-1)*c for k,c in enumerate(x)];bx=[(-m*m+2*k-k*k)*c for k,c in enumerate(x)]
                ay=[2*m*(k-1)*c for k,c in enumerate(y)];by=[(-m*m+2*k-k*k)*c for k,c in enumerate(y)]
                u,v=integ_coeff(add(conv(ax,ay),conv(bx,by)),-2);a+=sg*u;b+=sg*v
            x=q[i][0][1];y=p[j][0][1];u,v=integ_coeff(conv([(k-2)*c for k,c in enumerate(x)],[(k-2)*c for k,c in enumerate(y)]),-2);a+=2*sg*u;b+=2*sg*v
        z=polynomial_interval([a,F(b)],lo,hi);res.append(interval_mul((pilo,pihi),(z[0]/(D*D),z[1]/(D*D))))
    return res

def base_derivative(path,s):
    ps=[];D=None
    for j in range(5):
        v,E=reconstruct(bern(path,j));req(D is None or D==E,'same exact path denominator');D=E;ps.append(v)
    a,b=s.numerator,s.denominator;w=[4*math.comb(3,j)*a**j*(b-a)**(3-j) for j in range(4)]
    out=[[sum(w[k]*(ps[k+1][m][i]-ps[k][m][i]) for k in range(4)) for i in range(len(ps[0][0]))] for m in range(len(ps[0]))];return out,D*b**3

def cs(a,x):return [interval_mul(t,(x,x)) for t in a]
def ca(a,b):return [interval_add(x,y) for x,y in zip(a,b)]
def cc(a,x,y):return [interval_add(interval_mul(a[0],(x,x)),interval_mul(a[1],(-y,-y))),interval_add(interval_mul(a[0],(y,y)),interval_mul(a[1],(x,x)))]
def absb(a):return ceil_sqrt(absupper(a[0])**2+absupper(a[1])**2,18)

def test_force():
    from verify_angular_identities import ip,cos,sin
    q=[([0]*4,[1,-2,1,3],[0]*4,[-1,0,1,6]),velocities([1,2,-1,3],1),velocities([-2,1,3,-1],2)]
    p=[([0]*4,[-1,2,0,1],[0]*4,[1,0,0,2]),velocities([2,3,-1,1],1),velocities([-3,1,2,1],2)]
    arr=force_single(q,p)
    def amp(v,r):return sum(F(c)*r**(j-1) for j,c in enumerate(v))
    for r in (F(1),F(3,2),F(2)):
        for m,(a,b) in enumerate(arr[1:],1):
            re=te=F(0);cm,sm=cos(m),sin(m)
            for k,row in enumerate(q):
                U,V,Ut,Vt=(amp(x,r) for x in row);ck,sk=cos(k),sin(k)
                for n,row in enumerate(p):
                    R,T,Rt,Tt=(amp(x,r) for x in row);cn,sn=cos(n),sin(n)
                    re+=((Ut*R-U*Rt)*ip(sk,sn,cm)+(n*V*R+(Vt+V)*T)*ip(ck,cn,cm))/2
                    te+=((U*Tt-(k*V+U)*T)*ip(sk,cn,sm)+(n*V*T+(k*U+2*V)*R)*ip(ck,sn,sm))/2
            z=(sum(F(v,2)*r**(j-2) for j,v in enumerate(a)),sum(F(v,2)*r**(j-2) for j,v in enumerate(b)))
            req(z==(re,te),'independent exact Laurent sensitivity force evaluation')

def main(a):
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();w=json.loads(a.witness.read_text(encoding='utf8'));path=json.loads(a.path.read_text(encoding='utf8'));req(w['path_sha256']==digest(a.path),'same refined base path');s=F(w['s']);v=nu(s);x,y=F(w['lambda_real']),F(w['lambda_imag']);q,D,rq,qs=trial(w,'primal');p,E,rp,ps=trial(w,'adjoint');req(D==E,'common trial denominator')
    test_force();lo,hi=log8_interval(a.log_bits);pilo,pihi=pi_bounds();force=complex_force(q,p);Df=2*D*D;sumq=F(0);rows=[]
    for part in range(2):
        u=F(0)
        for m,(ar,at0) in enumerate(force[part][1:],1):
            f=[m*r+(j-2)*t for j,(r,t) in enumerate(zip(ar,at0))];_,z,_=norm_for_mode(m,f,Df,lo,hi);u+=z
        sumq+=u;rows.append(str(ceil_frac(u,35)))
    norm=ceil_sqrt(pihi*sumq,15);base,Db=reconstruct(at(path,s));der,Dd=base_derivative(path,s);C=dot_force(force,Df,base,Db,lo,hi,pilo,pihi);Cs=dot_force(force,Df,der,Dd,lo,hi,pilo,pihi)
    G=energy_pair(q,p,qs,ps,D,lo,hi,pilo,pihi);M,H=complex_pair(q,p,D,rq,rp,lo,hi,pilo,pihi);den=x*x+y*y;spring=(F(1,5)+F(5,4)*x/den,-F(5,4)*y/den)
    val=ca(ca(cs(G,v),C),ca(cc(M,x,y),cc([interval_const(h) for h in H],*spring)));par=ca(cs(G,F(2,78)-F(2,77)),Cs)
    ret={'classification':'RIGOROUS_SMOOTH_PAIR_SCALAR_RESIDUAL_AND_EXACT_EVEN_BASE_ERROR_FUNCTIONAL','s':str(s),'witness_sha256':digest(a.witness),'path_sha256':digest(a.path),
       'base_sensitivity_dual_upper':str(norm),'base_sensitivity_square_components':rows,'scalar_residual_real_interval':rat_bounds(val[0]),'scalar_residual_imag_interval':rat_bounds(val[1]),'scalar_residual_abs_upper':str(absb(val)),
       'parameter_derivative_numerator_real_interval':rat_bounds(par[0]),'parameter_derivative_numerator_imag_interval':rat_bounds(par[1]),'parameter_derivative_numerator_abs_upper':str(absb(par)),
       'energy_pair_real_interval':rat_bounds(G[0]),'energy_pair_imag_interval':rat_bounds(G[1]),'log_bits':a.log_bits,'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(ret,indent=2)+'\n',encoding='utf8');print('PASS sensitivity',s,ret['base_sensitivity_dual_upper'],ret['scalar_residual_abs_upper'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,required=True);p.add_argument('--witness',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--log-bits',type=int,default=2200);main(p.parse_args())
