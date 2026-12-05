"""Exact continuous primal/adjoint eigen-residual of a smooth odd witness.

All spatial/angular derivatives and convolutions are integer/rational.
The nonzero-mode dual residual uses the frozen scalar clamped adjoint ODE;
the independent mean has a first-order Dirichlet dual and an exact
harmonic wall-lift/rotor scalar. There is no finite test-space truncation.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse,hashlib,json,math,sys,time
sys.dont_write_bytecode=True
from path_rational import at,reconstruct,digest,req,nu,log8_interval,norm_for_mode,ceil_sqrt,ceil_frac,add,scale,conv,pad,horner,eval_deriv
from verify_base_residual import pack_signed,unpack_signed,moment,integral_poly,dict_conv,shift,polynomial_interval

def pi_bounds(n=160):
    def atan(q):
        z=sum(((-1)**k*F(1,q**(2*k+1)*(2*k+1)) for k in range(n)),F(0));t=z+(-1)**n*F(1,q**(2*n+1)*(2*n+1));return min(z,t),max(z,t)
    a,b=atan(5);c,d=atan(239);l=16*a-4*d;h=16*b-4*c;req(F(157,50)<l<h<F(22,7),'exact Machin pi enclosure');return l,h

def bases(N):
    d=N+3;x=[F(-9,7),F(2,7)];p=[[F(1)],x]
    for k in range(1,N+3):p.append(add(scale(conv(x,p[k]),F(2*k+1,k+1)),scale(p[k-1],F(-k,k+1))))
    bs=[];ms=[]
    for k in range(2,N+2):
        a,b=F(1,(2*k+1)*(2*k+3)),F(1,(2*k+1)*(2*k-1));q=pad(add(add(scale(p[k+2],a),scale(p[k],-a-b)),scale(p[k-2],b)),d+1)
        req(horner(q,1)==horner(q,8)==eval_deriv(q,1)==eval_deriv(q,8)==0,'clamped nonzero basis');bs.append(q)
    for n in range(1,N+1):
        q=pad(scale(add(p[n+1],scale(p[n-1],-1)),F(1,2*n+1)),d+1);req(horner(q,1)==horner(q,8)==0,'mean zero-end basis');ms.append(q)
    D0=math.lcm(63,*(z.denominator for row in bs+ms for z in row));return [[int(z*D0) for z in q] for q in bs],[[int(z*D0) for z in q] for q in ms],D0

def velocities(a,m):
    R=[m*v for v in a];T=[-j*v for j,v in enumerate(a)];return R,T,[(j-1)*v for j,v in enumerate(R)],[(j-1)*v for j,v in enumerate(T)]

def trial(d,which):
    M,N,bits=d['M'],d['N'],d['coefficient_bits'];z=d[which];req(len(z)==M+1 and len(z[0])==N+1 and all(len(row)==N for row in z[1:]),'global witness layout')
    bs,ms,D0=bases(N);D=D0*(1<<bits);L=N+5;out=[];rates=[];poly=[]
    for part in (0,1):
        coeff=[[int(v[part]) for v in row] for row in z];q=[];a0=[0]*L
        a0[0]=-64*(D0//63)*coeff[0][0];a0[2]=(D0//63)*coeff[0][0] # T = -w
        for j in range(L-1):
            if j>=len(ms[0]):break
            a0[j+1]-=sum(c*v[j] for c,v in zip(coeff[0][1:],ms))
        req(sum(a0[j]*F(8)**(j-1) for j in range(L))==0 and -sum(a0)==D0*coeff[0][0],'mean exact trace')
        q.append(([0]*L,a0,[0]*L,[(j-1)*v for j,v in enumerate(a0)]));rates.append(-sum(a0));ps=[]
        for m,row in enumerate(coeff[1:],1):
            a=pad([sum(c*v[j] for c,v in zip(row,bs)) for j in range(len(bs[0]))],L)
            req(horner(a,1)==horner(a,8)==eval_deriv(a,1)==eval_deriv(a,8)==0,'exact homogeneous trial traces');ps.append(a);q.append(velocities(a,m))
        out.append(q);poly.append(ps)
    return out,D,rates,poly

def convection(base,q,which):
    # Arrays of dimensionless force have exponent j-2. Common denominator
    # is 2*D_base*D_trial. Exact signed balanced packing makes every angular
    # accumulation an integer operation before the final unpacking.
    Mb=len(base);Mt=len(q)-1;L=len(base[0][0])+len(q[0][0])-1;vb=max(abs(x) for row in base for a in row for x in a);vt=max(abs(x) for row in q for a in row for x in a)
    cap=64*(Mb+Mt+1)**3*L*vb*max(1,vt);w=cap.bit_length()+4;req(cap<1<<(w-1),'strict balanced magnitude bound')
    b=[[pack_signed(a,w) for a in row] for row in base];v=[[pack_signed(a,w) for a in row] for row in q];ar=[0]*(Mb+Mt+1);at=[0]*len(ar);adj=(which=='adjoint')
    for k,(U,V,Ut,Vt) in enumerate(b,1):
        _,T,_,Tt=v[0]
        if adj:
            ar[k]+=-2*(V+Vt)*T;at[k]+=2*(-U*Tt+(k*V+U)*T)
        else:
            ar[k]+=2*(k*U+2*V)*T;at[k]+=2*(U*Tt+(k*V+U)*T)
        for n in range(1,Mt+1):
            R,T,Rt,Tt=v[n]
            if adj:
                A=-U*Rt+Ut*R;B=n*V*R+(V+Vt)*T;C=-U*Tt+(k*V+U)*T;D=n*V*T+(k*U+2*V)*R
            else:
                A=U*Rt+Ut*R;B=n*V*R+(k*U+2*V)*T;C=U*Tt+(k*V+U)*T;D=(Vt+V)*R+n*V*T
            m=k+n;ar[m]+=A-B if adj else A+B;at[m]+=C-D if not adj else C-D
            # sum: cs=sc=cc=1, ss=-1. Primal b=C-ss D=C+D,
            # adjoint b=C+ss D=C-D.
            if not adj:at[m]+=2*D
            if k!=n:
                m=abs(k-n);cs=1 if n>k else -1;sc=1 if k>n else -1
                ar[m]+=cs*A-sc*B if adj else cs*A+sc*B;at[m]+=C+D if adj else C-D
            else:
                # m=0 uses average rather than positive-mode Fourier norm.
                if adj:at[0]+=-U*Tt+(2*k*V+U)*T+(k*U+2*V)*R
                else:at[0]+=U*Tt+U*T-(Vt+V)*R
        if k%40==0:print('packed convection',which,k,'/',Mb,flush=True)
    return [(unpack_signed(a,w,L),unpack_signed(b,w,L)) for a,b in zip(ar,at)],L

def force_coeff(c,L,q0,q1,D0,D,vis,x,y,which):
    """Return nonzero scalar f_m=r(m a+b_t), mean f_0=r b."""
    # q0 is current real/imag part; q1 the other part with appropriate sign.
    S=math.lcm(2*D0*D,D*vis.denominator,D*x.denominator,D*y.denominator);tt=[S*t/D for t in (vis,x,y)];req(all(v.denominator==1 for v in tt),'exact common force denominator');zv,zx,zy=map(int,tt);sc=S//(2*D0*D)
    out=[];M=len(q0)-1
    for m,(a,b) in enumerate(c):
        z=[sc*(m*u+(j-2)*v) if m else sc*v for j,(u,v) in enumerate(zip(a,b))]
        if m<=M:
            R,T,_,_=q0[m];P,Q,_,_=q1[m]
            for i,(r,t,p,q) in enumerate(zip(R,T,P,Q)):
                h=(i-1)**2-m*m-1;ad=h*r-2*m*t;bd=h*t-2*m*r
                z[i]-=zv*(m*ad+(i-2)*bd if m else bd)
                if i+2>=len(z):z.extend([0]*(i+3-len(z)))
                am=zx*r+zy*p;bm=zx*t+zy*q;z[i+2]+=m*am+i*bm if m else bm
        out.append(z)
    return out,S

def mean_norm(c,S,lo,hi):
    active={i-1:v for i,v in enumerate(c) if v}
    if not active:return F(0)
    den=math.lcm(*(abs(j+1) for j in active if j!=-1),1);A={j:-v*(den//(j+1)) for j,v in active.items() if j!=-1};B={-1:-active[-1]*den} if -1 in active else {}
    L=(lo+hi)/2;G=horner(moment(-2,0),L);b=horner(add(integral_poly(shift(A,-1),0),integral_poly(shift(B,-1),1)),L);A[-1]=A.get(-1,0)-round(b/G)
    z=add(add(integral_poly(dict_conv(A,A),0),scale(integral_poly(dict_conv(A,B),1),2)),integral_poly(dict_conv(B,B),2));a,b=polynomial_interval(z,lo,hi);req(b>=0,'mean dual square enclosure');return b/(S*den)**2

def interval_add(a,b):return a[0]+b[0],a[1]+b[1]
def interval_mul(a,b):
    z=[x*y for x in a for y in b];return min(z),max(z)
def interval_const(x):return x,x
def absupper(a):return max(abs(a[0]),abs(a[1]))

def mean_lift(c,S,T,D,eta,eta_other,vis,x,y,which,lo,hi,pilo,pihi):
    # Physical lift wL=(64/r-r)/63, stored T_L=-wL.
    a={i-1:F(v,S) for i,v in enumerate(c) if v};z=integral_poly(dict_conv(a,{-1:F(-64,63),1:F(1,63)}),0);integ=polynomial_interval(z,lo,hi)
    trace=sum((i-2)*v for i,v in enumerate(T));integ=interval_add(integ,interval_const(vis*F(trace,D)))
    fluid=interval_mul((2*pilo,2*pihi),integ);k=F(5,4);den=x*x+y*y;rr=5*x+F(1,5)+k*x/den;ii=5*y-k*y/den
    # y is actual signed imaginary mass coefficient of the current part;
    # eta_other is chosen with the same sign convention as y.
    st=rr*eta/D+ii*eta_other/D
    return interval_add(fluid,interval_const(st))

def energy_sq(q,poly,D,lo,hi,pihi):
    s=F(0)
    for part in (0,1):
        c0=F(0);c1=0
        for m,p in enumerate(poly[part],1):
            a=[2*m*(j-1)*v for j,v in enumerate(p)];b=[(-m*m+2*j-j*j)*v for j,v in enumerate(p)];c=add(conv(a,a),conv(b,b))
            for j,v in enumerate(c):
                if j==2:c1+=v
                elif v:c0+=F(v,j-2)*(F(8)**(j-2)-1)
        _,u=polynomial_interval([c0,F(c1)],lo,hi);req(u>=0,'positive nonzero energy');s+=pihi*u/(D*D)
        T=q[part][0][1];a={i-1:(i-2)*v for i,v in enumerate(T) if v};z=integral_poly(dict_conv(a,a),0);_,u=polynomial_interval(z,lo,hi);req(u>=0,'positive mean energy');s+=2*pihi*u/(D*D)
    return s

def test_convolution():
    from verify_angular_identities import ip,cos,sin
    b=[velocities([2,3,-1,1],1),velocities([-3,1,2,1],2)]
    q=[([0]*4,[1,-2,1,3],[0]*4,[-1,0,1,6]),velocities([1,2,-1,3],1),velocities([-2,1,3,-1],2)]
    def amp(v,r):return sum(F(c)*r**(j-1) for j,c in enumerate(v))
    for lab in ('primal','adjoint'):
        rows,_=convection(b,q,lab)
        for r in (F(1),F(3,2),F(2)):
            for m,(a,b0) in enumerate(rows):
                re=te=F(0);div=2 if m else 4;cm,sm=cos(m),sin(m)
                for k,row in enumerate(b,1):
                    U,V,Ut,Vt=(amp(v,r) for v in row);Q=(Vt-k*U-V)/2;ck,sk=cos(k),sin(k)
                    for n,row in enumerate(q):
                        R,T,Rt,Tt=(amp(v,r) for v in row);cn,sn=cos(n),sin(n);cs=ip(ck,sn,sm);sc=ip(sk,cn,sm);cc=ip(ck,cn,cm);ss=ip(sk,sn,cm)
                        sr0=2*(Ut*R*cs-Q*T*sc)/div;st0=-2*(Q*R*ss+Ut*T*cc)/div
                        ar=((-U*Rt+Ut*R)*cs-(n*V*R+(V+Vt)*T)*sc)/div;at=((-U*Tt+(k*V+U)*T)*cc+(n*V*T+(k*U+2*V)*R)*ss)/div
                        re+=ar if lab=='adjoint' else sr0-ar;te+=at if lab=='adjoint' else st0-at
                got=(sum(F(v,2)*r**(j-2) for j,v in enumerate(a)),sum(F(v,2)*r**(j-2) for j,v in enumerate(b0)))
                req(got==(re,te),'packed odd force independent exact Laurent evaluation')

def main(a):
    req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True);t0=time.perf_counter();d=json.loads(a.witness.read_text(encoding='utf8'));p=json.loads(a.path.read_text(encoding='utf8'));req(d['path_sha256']==digest(a.path),'same smooth base path');s=F(d['s']);v=nu(s);x=F(d['lambda_real']);y=F(d['lambda_imag']);y=-y if a.which=='adjoint' else y
    test_convolution();base,D0=reconstruct(at(p,s));base=[velocities(z,m) for m,z in enumerate(base,1)];q,D,rates,poly=trial(d,a.which);lo,hi=log8_interval(a.log_bits);pilo,pihi=pi_bounds();allsq=F(0);meanlift=[];report=[]
    for part in (0,1):
        c,L=convection(base,q[part],a.which); # real part gets -y*imag, imag +y*real
        ym=-y if part==0 else y;f,S=force_coeff(c,L,q[part],q[1-part],D0,D,v,x,ym,a.which)
        # force_coeff uses current-part signed cross coefficient; lift uses
        # actual lambda imaginary sign times the signed other rate.
        mean=mean_norm(f[0],S,lo,hi);other=-rates[1] if part==0 else rates[0];lift=mean_lift(f[0],S,q[part][0][1],D,rates[part],other,v,x,y,a.which,lo,hi,pilo,pihi);meanlift.append(lift)
        nsum=F(0);rows=[]
        for m,z in enumerate(f[1:],1):
            _,u,w=norm_for_mode(m,z,S,lo,hi);nsum+=u;rows.append(str(ceil_frac(u,36)))
            if m%40==0:print('mode residual',a.which,part,m,float(nsum),flush=True)
        allsq+=pihi*nsum+2*pihi*mean;report.append({'part':part,'nonzero_square_sum':str(ceil_frac(nsum,36)),'mean_zero_trace_square':str(ceil_frac(mean,36)),'per_nonzero_mode_upper':rows})
    al=absupper(meanlift[0]);bl=absupper(meanlift[1]);lift_sq=(al*al+bl*bl)/(F(256,63)*pilo);allsq+=lift_sq;en=energy_sq(q,poly,D,lo,hi,pihi)
    out={'classification':'RIGOROUS_CONTINUOUS_SMOOTH_ODD_EIGENFUNCTION_DUAL_RESIDUAL_AT_EXACT_APPROXIMATE_BASE','which':a.which,'s':str(s),'lambda_real':d['lambda_real'],'lambda_imag':d['lambda_imag'],
       'path_sha256':digest(a.path),'witness_sha256':digest(a.witness),'residual_upper':str(ceil_sqrt(allsq,18)),'residual_square_upper':str(ceil_frac(allsq,35)),
       'energy_upper':str(ceil_sqrt(en,15)),'mean_lift_real_abs_upper':str(ceil_frac(al,20)),'mean_lift_imag_abs_upper':str(ceil_frac(bl,20)),
       'mean_lift_dual_square_upper':str(ceil_frac(lift_sq,35)),'parts':report,'log_bits':a.log_bits,'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS',a.which,s,out['residual_upper'],out['energy_upper'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,required=True);p.add_argument('--witness',type=Path,required=True);p.add_argument('--which',choices=['primal','adjoint'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--log-bits',type=int,default=2200);main(p.parse_args())
