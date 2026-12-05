"""Integer Laurent audit of all angular coefficient formulas (small orders).

Each Laurent coefficient is a Gaussian integer representing twice the
trig polynomial. Triple products have scale 8, and integration / (pi/2)
multiplies the constant coefficient by 4. Gaussian integer arithmetic
is explicitly implemented by integer pairs, no floating complex numbers.
"""
from itertools import product
import argparse,json
from pathlib import Path

def add(z,w):return (z[0]+w[0],z[1]+w[1])
def mul(z,w):return (z[0]*w[0]-z[1]*w[1],z[0]*w[1]+z[1]*w[0])
def cos(n):return {n:(1,0),-n:(1,0)} if n else {0:(2,0)}
def sin(n):return {n:(0,-1),-n:(0,1)} if n else {}
def ip(f,g,h):
    z=(0,0)
    for i,x in f.items():
        for j,y in g.items():
            z=add(z,mul(mul(x,y),h.get(-i-j,(0,0))))
    assert z[1]==0 and z[0]%2==0
    return z[0]//2

def tr(m,k,n):
    s=int(m==k+n);d=int(m==abs(k-n) and k!=n)
    return s+d,d-s,s+(1 if n>k else -1)*d,s+(1 if k>n else -1)*d

def expected(m,k,n,U,V,Ut,Vt,R,T,Rt,Tt,Rb,Tb,odd):
    if n==0 and m==0:return 0
    if n==0:return 2*(Rb*(k*U+2*V)*T+Tb*(U*Tt+(k*V+U)*T)) if m==k else 0
    if m==0:return 2*Tb*(U*Tt+U*T-(Vt+V)*R) if n==k else 0
    cc,ss,cs,sc=tr(m,k,n)
    if odd:return Rb*(cs*(U*Rt+Ut*R)+sc*(n*V*R+(k*U+2*V)*T))+Tb*(cc*(U*Tt+(k*V+U)*T)-ss*((Vt+V)*R+n*V*T))
    return Rb*(cc*(U*Rt+Ut*R)-ss*(n*V*R+(k*U+2*V)*T))+Tb*(cs*(U*Tt+(k*V+U)*T)+sc*((Vt+V)*R+n*V*T))

def actual(m,k,n,U,V,Ut,Vt,R,T,Rt,Tt,Rb,Tb,odd):
    ck,sk=cos(k),sin(k)
    if odd:
        ar,at,dr,dt=sin(n),cos(n),cos(n),sin(n);R=0 if n==0 else R;Rt=0 if n==0 else Rt
        # physical amplitudes R sin, -T cos, phi derivative nR cos, nT sin.
        rr=sin(m);tt=cos(m);sr=1;st=-1;rphi=n; tphi=n;T=-T;Tt=-Tt;tphi=-n
    else:
        ar,at,dr,dt=cos(n),sin(n),sin(n),cos(n);rr=cos(m);tt=sin(m)
        sr=st=1;rphi=-n;tphi=n
    x=sr*Rb*(U*Rt*ip(ck,ar,rr)+Ut*R*ip(ar,ck,rr)+V*rphi*R*ip(sk,dr,rr)
                 -k*U*T*ip(at,sk,rr)-2*V*T*ip(sk,at,rr))
    y=st*Tb*(U*Tt*ip(ck,at,tt)+Vt*R*ip(ar,sk,tt)+V*tphi*T*ip(sk,dt,tt)
                 +k*V*T*ip(at,ck,tt)+U*T*ip(at,ck,tt)+V*R*ip(sk,ar,tt))
    return x+y

def main(a):
    c=0
    # Bilinearity in four base and four trial amplitudes, linear in the
    # test amplitudes; each unit combination is independently checked.
    for odd in (False,True):
        for m,k,n in product(range(0 if odd else 1,9),range(1,7),range(0 if odd else 1,7)):
            for i,j,l in product(range(4),range(4),range(2)):
                z=[int(h==i) for h in range(4)]+[int(h==j) for h in range(4)]+[int(h==l) for h in range(2)]
                if odd and (m==0 and z[8] or n==0 and (z[4] or z[6])):continue
                q=actual(m,k,n,*z,odd);p=expected(m,k,n,*z,odd)
                if q!=p:raise RuntimeError((m,k,n,odd,z,q,p))
                c+=1
    out={'classification':'EXACT_INTEGER_SMALL_ORDER_ANGULAR_IDENTITY_AUDIT','checks':c,'passed':True}
    if a.out.exists():raise RuntimeError('fresh output')
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args())
