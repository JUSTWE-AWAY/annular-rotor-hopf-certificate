"""Independent exact integer Laurent audit of the odd force kernel."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import argparse,json,sys
import numpy as np
from verify_angular_identities import ip,cos,sin
from odd_force import coeffs

def exact_force(m,k,n,z):
    U,V,Ut,Vt,R,T,Rt,Tt=map(F,z);Q=(Vt-k*U-V)/2;ck,sk=cos(k),sin(k);cn,sn=cos(n),sin(n);cm,sm=cos(m),sin(m);div=2 if m else 4
    cs=ip(ck,sn,sm);sc=ip(sk,cn,sm);cc=ip(ck,cn,cm);ss=ip(sk,sn,cm)
    sr=2*(Ut*R*cs-Q*T*sc)/div;st=-2*(Q*R*ss+Ut*T*cc)/div
    ar=((-U*Rt+Ut*R)*cs-(n*V*R+(V+Vt)*T)*sc)/div
    at=((-U*Tt+(k*V+U)*T)*cc+(n*V*T+(k*U+2*V)*R)*ss)/div
    return sr,st,ar,at

def main(a):
    c=0
    for m,k,n in product(range(6),range(1,5),range(5)):
        for i,j in product(range(4),range(4)):
            z=[int(h==i) for h in range(4)]+[int(h==j) for h in range(4)]
            if n==0 and (z[4] or z[6]):continue
            S=np.zeros((1,7,1));S[0,3:,0]=z[4:];B=np.zeros((4,4,1));B[k-1,:,0]=z[:4]
            s,t=coeffs(np.array([m]),np.array([n]),S,B,np.array([1.]),0.)
            got=[float(x) for x in s.flatten()]+[float(x.real) for x in t.flatten()]
            ex=exact_force(m,k,n,z)
            if [F.from_float(x) for x in got]!=list(ex):raise RuntimeError((m,k,n,z,got,ex))
            c+=1
    o={'classification':'EXACT_LAURENT_AUDIT_OF_ODD_MIXED_FORCE_FORMULAS','checks':c,'passed':True};print(o)
    if a.out.exists():raise RuntimeError('fresh output')
    a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);main(p.parse_args())
