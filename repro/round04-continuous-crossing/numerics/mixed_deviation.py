"""Tighter exact weighted P-to-Q multiplication bound for base changes."""
from fractions import Fraction as F
from pathlib import Path
import argparse,json,math,time

def ceil(x,d=18):
    D=10**d;return F(-((-x.numerator*D)//x.denominator),D)
def root(x,d=18):
    D=10**d;v=x.numerator*D*D;w=x.denominator;k=math.isqrt(v//w);k+=int(k*k*w<v);return F(k,D)

def logup(x):
    q=(x-1)/(x+1);n=28
    return 2*sum((q**(2*j+1)/(2*j+1) for j in range(n)),F(0))+2*q**(2*n+1)/((2*n+1)*(1-q*q))

def bounds(tail,d):
    B=list(map(F,tail['cell_strain_upper']));H=list(map(F,tail['cell_full_gradient_upper']));V=list(map(F,tail['cell_r_times_velocity_upper']));N=len(B);elllo=F(2079,1000)
    q={'strain_even':F(0),'strain_odd':F(0),'gradient_even':F(0),'gradient_odd':F(0)};tr=F(0);prod=F(0);mass=F(0)
    for l,r,m in d['cells']:
        l,r=F(l),F(r);hh=logup(r/l);d0=hh*hh/F(157,50)**2;di=max(d0,F(1,m*m)) if m else 4*d0
        js=[j for j in range(N) if l<1+F(7*(j+1),N) and r>1+F(7*j,N)]
        bc=max(B[j] for j in js);hc=max(H[j] for j in js);vc=max(V[j] for j in js)
        t=logup(r);o=logup(8/l);e=min(t,o,t*o/elllo)
        for k,w in (('strain',bc),('gradient',hc)):
            q[k+'_even']+=ceil(w*w*di*hh*e);q[k+'_odd']+=ceil(w*w*di*hh*o)
        tr=max(tr,ceil(vc*vc*di));prod=max(prod,ceil(bc*di));mass=max(mass,ceil(r*r*di))
    # ||K-I|| <= ||Z|| ||U|| from previous checked dyadic witness.
    Kdiff=F(2033,1000)
    even=2*root(q['strain_even'])+Kdiff*(root(tr)+root(q['gradient_even']))
    return {'multiplication_square_upper':{k:str(x) for k,x in q.items()},'transport_square_upper':str(tr),'production_upper':str(prod),'mass_upper':str(mass),
        'even_mixed_delta_upper':str(ceil(even,12)),'even_mixed_delta_display':float(even)}

def main(a):
    if a.out.exists():raise RuntimeError('fresh output')
    d=json.loads(a.layout.read_text(encoding='utf8'));out=[]
    for p in a.deviations:
        st=json.loads(p.read_text(encoding='utf8'));row=bounds(st['bounds']['absolute_envelope'],d);row['j']=st['bernstein_index'];out.append(row);print('j',row['j'],row['even_mixed_delta_display'])
    a.out.write_text(json.dumps({'classification':'EXACT_WEIGHTED_P_TO_Q_MIXED_BASE_DEVIATION_BOUNDS','rows':out},indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--deviations',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
