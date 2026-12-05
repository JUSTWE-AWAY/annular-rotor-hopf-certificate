"""Exact Stokes-mode residual and a sharper stable initial Re interval."""
from fractions import Fraction as F
from pathlib import Path
import argparse,json,math,hashlib

def req(c,s):
    if not c:raise RuntimeError(s)
def add(a,b,k=F(1)):
    z=dict(a)
    for i,v in b.items():z[i]=z.get(i,0)+k*v
    return {i:v for i,v in z.items() if v}
def mul(a,b):
    z={}
    for (i,j),x in a.items():
        for (k,l),y in b.items():z[i+k,j+l]=z.get((i+k,j+l),0)+x*y
    return {i:v for i,v in z.items() if v}
def deriv(a):
    z={}
    for (i,j),v in a.items():
        if i:z[i,j]=z.get((i,j),0)+i*v
        if j:z[i,j-1]=z.get((i,j-1),0)+j*v
    return z
def log8(bits=160):
    x=F(1,3);n=bits//2+10;l=6*sum(x**(2*j+1)/(2*j+1) for j in range(n));h=l+6*x**(2*n+1)/((2*n+1)*(1-x*x));return l,h
def moment(j,k):
    if j==0:return {k+1:F(1,k+1)}
    p=F(8)**j
    if k==0:return {0:F(p-1,j)}
    if k==1:return {0:F(1-p,j*j),1:F(p,j)}
    if k==2:return {0:F(2*(p-1),j**3),1:F(-2*p,j*j),2:F(p,j)}
    raise RuntimeError('maximum log degree 2')
def pi():
    def atr(q):
        n=80;z=sum((-1)**j*F(1,q**(2*j+1)*(2*j+1)) for j in range(n));h=z+F(1,q**(2*n+1)*(2*n+1));return z,h
    l,h=atr(5);x,y=atr(239);return 16*l-4*y,16*h-4*x
def root(x,k=14):
    n=10**k;a=x.numerator*n*n;b=x.denominator;s=math.isqrt(a//b);s+=int(s*s*b<a);return F(s,n)
def pol_interval(a,l,h):
    x=y=F(0)
    for i in range(max(a)+1-1,-1,-1):
        z=[x*l,x*h,y*l,y*h];v=a.get(i,0);x=min(z)+v;y=max(z)+v
    return x,y
def main(a):
    req(not a.out.exists(),'fresh evidence');G={(0,0):63,(0,1):-130,(2,0):1,(-2,0):-64};Gp=deriv(G);Gpp=deriv(Gp);Gppp=deriv(Gpp);P=add(add(mul(G,Gp),mul(G,Gp)),mul(Gp,Gp));P=add(P,mul(Gp,Gpp),F(1,2));P=add(P,mul(G,Gppp),F(-1,2));P={(i+1,j):v for (i,j),v in P.items()};Q=mul(P,P);A={}
    for (i,j),v in Q.items():A=add(A,moment(i,j),v)
    lo,hi=log8();pilo,pihi=pi();l,h=pol_interval(A,lo,hi);req(l>0 and 130*lo>126,'positive norm and C denominator');d=root(pihi*h)/(3*(130*lo-126)**2);res=F(math.ceil(d*10**6),10**6)
    # ||U_s||inf<1.7; homogeneous coupled mass <=4.406611 by Round04.
    mass=F(4406611,10**6);req((F(17,10))**2*mass<F(18,5)**2,'real linear production bound');m=F(18,5);C=F(21,5)
    # Search rational radii and viscosities, then independently exact gate.
    candidates=[]
    for j in range(1,2001):
        r=F(j,1000);v=max(m+(res+C*r*r)/r,m+2*C*r,m+6*r);n=F(math.floor(v*100)+1,100);candidates.append((n,r))
    n,r=min(candidates);req(res+C*r*r<(n-m)*r and 2*C*r<n-m and m+6*r<n,'strict inverse, Newton, and full real energy gates');out={'classification':'RIGOROUS_EXPLICIT_INITIAL_CONTINUOUS_STABILITY_INTERVAL','residual_upper':str(res),'viscosity_lower':str(n),'Re_upper':str(2/n),'steady_energy_radius':str(r),'real_stokes_production_upper':str(m),'mass_upper':str(mass),'Newton_self_map_slack':str((n-m)*r-res-C*r*r),'Newton_contraction_upper':str(2*C*r/(n-m)),'full_energy_margin':str(n-m-6*r),'forcing_polynomial':{str(k):str(v) for k,v in P.items()},'norm_squared_polynomial_in_log8':{str(k):str(v) for k,v in A.items()},'display':{'residual':float(res),'viscosity_lower':float(n),'Re_upper':float(2/n),'radius':float(r)}};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(out['classification'],out['display'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args())
