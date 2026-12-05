"""Exact base differences from the frozen Re77 field, on the same Gauss cells.

For Bernstein index j, W_j=U_j-U_frozen. Only zero-trace differences are
enclosed. Also exports rigorous weighted mass/production bounds deduced
from the simple exact modewise Bernstein method (not sampled gradients).
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time,zipfile
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from arb_cells import A,ub,flatten_balls,save_array,digest,req,exact_local_polynomial,poly_bound
from arb_weights import weights
from path_rational import bern,nu
from verify_base_residual import reconstruct, strain_tail, ceil_frac, log8_interval
from verify_parameter_local import exact_energy
from flint import ctx

def align(ps,ds,old,do):
    D=math.lcm(ds,do);md=max(len(ps),len(old));nn=max(len(ps[0]),len(old[0]));out=[]
    for m in range(md):
        a=ps[m] if m<len(ps) else [];b=old[m] if m<len(old) else []
        out.append([(a[i]*(D//ds) if i<len(a) else 0)-(b[i]*(D//do) if i<len(b) else 0) for i in range(nn)])
    return out,D

def logup(x):
    q=(x-1)/(x+1);n=24
    return 2*sum((q**(2*j+1)/(2*j+1) for j in range(n)),F(0))+2*q**(2*n+1)/((2*n+1)*(1-q*q))

def bound_weight(tail,layout):
    B=list(map(F,tail['cell_strain_upper']));V=list(map(F,tail['cell_r_times_velocity_upper']));H=list(map(F,tail['cell_full_gradient_upper']));N=len(B)
    full={k:F(0) for k in ('strain_even','strain_odd','gradient_even','gradient_odd','velocity_even','velocity_odd')}
    elllo=F(2079,1000);lo,_=log8_interval(100);req(lo>elllo,'log length lower')
    for j in range(N):
        a,b=1+F(7*j,N),1+F(7*(j+1),N);h=logup(b/a);o=logup(F(8)/a);t=logup(b);e=min(o,t,t*o/elllo)
        for k,v in [('strain',B[j]),('gradient',H[j]),('velocity',V[j]**2)]:
            full[k+'_even']+=ceil_frac(v*h*e,16);full[k+'_odd']+=ceil_frac(v*h*o,16)
    qmax={k:F(0) for k in ('strain','gradient','velocity','mass')}
    for a,b,m in layout['cells']:
        a,b=F(a),F(b);js=[j for j in range(N) if a<1+F(7*(j+1),N) and b>1+F(7*j,N)]
        h=logup(b/a);rh=h*h/F(157,50)**2;t=max(rh,F(1,m*m)) if m else 4*rh
        req(m or a==1 or b==8,'only physical zero-cutoff cells')
        for k,v in [('strain',max(B[j] for j in js)),('gradient',max(H[j] for j in js)),('velocity',max(V[j] for j in js)**2),('mass',b*b)]:
            qmax[k]=max(qmax[k],ceil_frac(v*t,16))
    return {k:str(v) for k,v in full.items()},{k:str(v) for k,v in qmax.items()}

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True)
    d=json.loads(a.layout.read_text(encoding='utf8'));st=json.loads(a.brackets.read_text(encoding='utf8'));req(st['layout_sha256']==digest(a.layout),'frozen layout')
    path=json.loads(a.path.read_text(encoding='utf8'));old=json.loads(a.reference.read_text(encoding='utf8'));u=bern(path,a.j);s=F(a.j,4)
    ps,ds=reconstruct(u);os,do=reconstruct(old);w,D=align(ps,ds,os,do)
    ll,lh=log8_interval(800);e0,e1=exact_energy(w,D,ll,lh)
    tail=strain_tail(w,D,nu(s),6,[]);full,qt=bound_weight(tail,d)
    tab={'energy_square_upper':str(ceil_frac(e1,15)),'energy_square_lower':str(e0),'absolute_envelope':tail,'full_weight_upper':full,'tail_weight_upper':qt}
    print('j',a.j,'energy square',float(e1),'tail weight', {k:float(F(v)) for k,v in qt.items()},flush=True)
    G=weights([tuple(map(F,row)) for row in st['gauss_brackets']]);rec=[];MB=len(w)
    for i,(l,r,m) in enumerate(d['cells']):
        l,r=F(l),F(r);ta=A(l).log();tb=A(r).log();tc=(ta+tb)/2;h=(tb-ta)/2;rho=2*h
        tt=[tc+h*x for x,z in G];rr=[t.exp() for t in tt]
        c=(l+r)/2;rc=tc.exp();rcmax=(tc+rho).exp();invmax=(-tc+rho).exp();R=abs(rc-A(c))+rc*(rho.exp()-1)
        base=[];ab=[]
        for k,row in enumerate(w,1):
            p,p1,p2=exact_local_polynomial(row,D,c);vv=[(p(x-A(c)),p1(x-A(c)),p2(x-A(c))) for x in rr]
            base.append([[k*b/x for x,(b,t,d0) in zip(rr,vv)],[-t for b,t,d0 in vv],[k*(t-b/x) for x,(b,t,d0) in zip(rr,vv)],[-x*d0 for x,(b,t,d0) in zip(rr,vv)]])
            b,t,z=(poly_bound(o,R) for o in (p,p1,p2));ab.append([k*b*invmax,t,k*(t+b*invmax),rcmax*z])
        cm,cr=flatten_balls([v for row in base for v in row]);dest=a.out/f'dev-{i:03d}.npz'
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            save_array(z,'base_mid',cm,(MB,4,64));save_array(z,'base_rad',cr,(MB,4,64));save_array(z,'base_abs',[ub(x) for v in ab for x in v],(MB,4))
        rec.append({'cell':i,'sha256':digest(dest)});print('difference',a.j,'cell',i,flush=True)
    out={'classification':'VALIDATED_EXACT_BERNSTEIN_BASE_DIFFERENCE_NODES_AND_ENVELOPES','path_sha256':digest(a.path),'reference_sha256':digest(a.reference),'layout_sha256':digest(a.layout),
         'bernstein_index':a.j,'nu':str(nu(s)),'angular_modes':MB,'order':64,'arb_precision':ctx.prec,'bounds':tab,'cells':rec,'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS',a.j,out['elapsed_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--path',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--layout',type=Path,required=True);p.add_argument('--brackets',type=Path,required=True);p.add_argument('--j',type=int,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
