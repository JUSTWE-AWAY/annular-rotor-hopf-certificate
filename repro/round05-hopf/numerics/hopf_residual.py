"""Exact continuous residuals of the two even Hopf quadratic corrections."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'))
from path_rational import at,reconstruct,digest,req,nu,log8_interval,norm_for_mode,ceil_sqrt,ceil_frac,add,scale,pad,horner,eval_deriv
from global_eigen_residual import trial,bases,velocities,force_coeff,energy_sq,pi_bounds
from verify_base_residual import pack_signed,unpack_signed

def htrial(d,lab):
    M,N,bits=d['M'],d['N'],d['coefficient_bits'];z=d[lab];req(len(z)==M and all(len(x)==N for x in z),'even correction witness');bs,ms,D0=bases(N);D=D0*(1<<bits);L=N+5;out=[];poly=[]
    for part in (0,1):
        r=[([0]*L,[0]*L,[0]*L,[0]*L)];ps=[]
        for m,row in enumerate(z,1):
            a=pad([sum(v[part]*p[j] for v,p in zip(row,bs)) for j in range(len(bs[0]))],L);req(horner(a,1)==horner(a,8)==eval_deriv(a,1)==eval_deriv(a,8)==0,'exact correction traces');ps.append(a);r.append(velocities(a,m))
        out.append(r);poly.append(ps)
    return out,D,poly

def pack_pair(base,q):
    L=len(base[0][0])+len(q[0][0])-1;v=max(abs(x) for rr in base for a in rr for x in a);w=max(abs(x) for rr in q for a in rr for x in a);cap=64*(len(base)+len(q)+1)**3*L*max(1,v)*max(1,w);bits=cap.bit_length()+4
    return [[pack_signed(a,bits) for a in r] for r in base],[[pack_signed(a,bits) for a in r] for r in q],L,bits

def even_conv(base,q,adj=False):
    b,v,L,bits=pack_pair(base,q);ar=[0]*(len(base)+len(q));at=ar.copy()
    for k,(U,V,Ut,Vt) in enumerate(b,1):
        for n in range(1,len(v)):
            R,T,Rt,Tt=v[n]
            if adj:A=-U*Rt+Ut*R;B=n*V*R+(V+Vt)*T;C=-U*Tt+(k*V+U)*T;D=-n*V*T-(k*U+2*V)*R
            else:A=U*Rt+Ut*R;B=n*V*R+(k*U+2*V)*T;C=U*Tt+(k*V+U)*T;D=(Vt+V)*R+n*V*T
            ar[k+n]+=A-B if adj else A+B;at[k+n]+=C+D
            if k!=n:
                m=abs(k-n);ar[m]+=A+B if adj else A-B;at[m]+=(1 if n>k else -1)*C+(1 if k>n else -1)*D
        if k%40==0:print('even correction convection k',k,flush=True)
    return [(unpack_signed(x,bits,L),unpack_signed(y,bits,L)) for x,y in zip(ar,at)],L

def odd_product(q,p):
    b,v,L,bits=pack_pair(q,p);ar=[0]*(len(q)+len(p)-1);at=ar.copy();_,V,_,_=b[0]
    for n in range(1,len(v)):
        R,T,Rt,Tt=v[n];ar[n]+=-2*(n*V*R+V*T);at[n]+=-2*(n*V*T+V*R)
    for k in range(1,len(b)):
        U,V,Ut,Vt=b[k];_,T,_,Tt=v[0];ar[k]+=-2*V*T;at[k]+=-2*U*Tt
        for n in range(1,len(v)):
            R,T,Rt,Tt=v[n];A=U*Rt;B=n*V*R+V*T;C=U*Tt;D=n*V*T+V*R
            ar[k+n]+=-A-B;at[k+n]+=-C-D
            if k!=n:
                m=abs(k-n);ar[m]+=A-B;at[m]+=-(1 if k>n else -1)*C-(1 if n>k else -1)*D
    return [(unpack_signed(x,bits,L),unpack_signed(y,bits,L)) for x,y in zip(ar,at)]

def combine(a,b,sg=1,mul=1):return [(scale(add(x,scale(z,sg)),mul),scale(add(y,scale(w,sg)),mul)) for (x,y),(z,w) in zip(a,b)]

def forcing(q,lab):
    a=odd_product(q[0],q[0]);b=odd_product(q[1],q[1]);z=combine(a,b,1 if lab=='h11' else -1,2)
    if lab=='h11':return z,[(scale(x,0),scale(y,0)) for x,y in z]
    c=odd_product(q[0],q[1]);d=odd_product(q[1],q[0]);return z,combine(c,d,1,2)

def scalarforce(z,m):return [m*a+(j-2)*b for j,(a,b) in enumerate(zip(*z))]

def test_forms():
    from verify_angular_identities import actual,ip,cos,sin
    base=[velocities([1,-2,3,2],1),velocities([2,1,-2,3],2)];q=[([0]*4,[1,2,-1,1],[0]*4,[-1,0,-1,2]),velocities([2,3,1,-1],1),velocities([-1,2,3,1],2)]
    for lab in ('even','adj','odd'):
        rows=even_conv(base,q,lab=='adj')[0] if lab in ('even','adj') else odd_product(q,q)
        for r in (F(1),F(3,2),F(2)):
            def amp(row):return [sum(F(z)*r**(i-1) for i,z in enumerate(a)) for a in row]
            for m,(a,b) in enumerate(rows[1:],1):
                x=y=F(0)
                if lab in ('even','adj'):
                    for k,u in enumerate(base,1):
                        for n,v in enumerate(q[1:],1):
                            U,V,Ut,Vt=amp(u);R,T,Rt,Tt=amp(v)
                            if lab=='even':x+=actual(m,k,n,U,V,Ut,Vt,R,T,Rt,Tt,1,0,False);y+=actual(m,k,n,U,V,Ut,Vt,R,T,Rt,Tt,0,1,False)
                            else:
                                ck,sk,cn,sn=cos(k),sin(k),cos(n),sin(n);x+=(-U*Rt+Ut*R)*ip(ck,cn,cos(m))+(n*V*R+(V+Vt)*T)*ip(sk,sn,cos(m));y+=(-U*Tt+(k*V+U)*T)*ip(ck,sn,sin(m))+(-n*V*T-(k*U+2*V)*R)*ip(sk,cn,sin(m))
                else:
                    for k,u in enumerate(q):
                        U,V,Ut,Vt=amp(u);ck,sk=cos(k),sin(k)
                        for n,v in enumerate(q):
                            R,T,Rt,Tt=amp(v);cn,sn=cos(n),sin(n);x+=U*Rt*ip(sk,sn,cos(m))-V*(n*R+T)*ip(ck,cn,cos(m));y+=-U*Tt*ip(sk,cn,sin(m))-V*(n*T+R)*ip(ck,sn,sin(m))
                z=(sum(F(c)*r**(j-2) for j,c in enumerate(a)),sum(F(c)*r**(j-2) for j,c in enumerate(b)));req(z==(x,y),'exact independent Laurent correction force')

def main(a):
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();d=json.loads(a.correction.read_text(encoding='utf8'));w=json.loads(a.witness.read_text(encoding='utf8'));p=json.loads(a.path.read_text(encoding='utf8'));req(d['eigen_witness_sha256']==digest(a.witness) and d['base_path_sha256']==digest(a.path),'same floating-seed inputs');s=F(w['s']);v=nu(s);om=F(w['lambda_imag']);lab=a.which
    test_forms();h,Dh,hp=htrial(d,lab);q,Dq,_,_=trial(w,'primal');base,Db=reconstruct(at(p,s));base=[velocities(x,m) for m,x in enumerate(base,1)];adj=lab.startswith('z');Df=2*Dq*Dq
    if adj:
        from global_sensitivity import complex_force
        pr,Dp,_,_=trial(w,'adjoint');req(Dp==Dq,'common eigen pair denominator');qc=q if lab=='z11' else [q[0],[[[-x for x in row] for row in v0] for v0 in q[1]]]
        ff=complex_force(qc,pr);f=(ff[0],[(scale(x,-1),scale(y,-1)) for x,y in ff[1]])
    else:f=forcing(q,lab)
    lo,hi=log8_interval(a.log_bits);pilo,pihi=pi_bounds();tot=F(0);rows=[]
    for part in (0,1):
        c,L=even_conv(base,h[part],adj);y=F(0) if lab.endswith('11') else 2*om*(-1 if part==0 else 1)*(-1 if adj else 1);g,S=force_coeff(c,L,h[part],h[1-part],Db,Dh,v,F(0),y,'adjoint' if adj else 'primal');den=math.lcm(S,Df);vals=[]
        for m in range(1,max(len(g),len(f[part]))):
            a0=scale(g[m],den//S) if m<len(g) else [0];a1=scale(scalarforce(f[part][m],m),den//Df) if m<len(f[part]) else [0];z=add(a0,scale(a1,1 if lab=='h20' else -1));_,u,_=norm_for_mode(m,z,den,lo,hi);vals.append(u)
            if m%80==0:print('correction residual',lab,part,m,float(sum(vals)),flush=True)
        tot+=pihi*sum(vals);rows.append({'part':part,'square_sum':str(ceil_frac(sum(vals),35))})
    E=energy_sq(h,hp,Dh,lo,hi,pihi);ret={'classification':'RIGOROUS_CONTINUOUS_EVEN_QUADRATIC_CORRECTION_RESIDUAL_AT_SMOOTH_APPROXIMATE_EIGEN_AND_BASE','which':lab,'s':str(s),
       'correction_sha256':digest(a.correction),'witness_sha256':digest(a.witness),'path_sha256':digest(a.path),'residual_upper':str(ceil_sqrt(tot,18)),'energy_upper':str(ceil_sqrt(E,15)),'parts':rows,'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(ret,indent=2)+'\n',encoding='utf8');print('PASS correction residual',lab,ret['residual_upper'],ret['energy_upper'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--path',type=Path,required=True);p.add_argument('--witness',type=Path,required=True);p.add_argument('--correction',type=Path,required=True);p.add_argument('--which',choices=['h11','h20','z11','z20'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--log-bits',type=int,default=2600);main(p.parse_args())
