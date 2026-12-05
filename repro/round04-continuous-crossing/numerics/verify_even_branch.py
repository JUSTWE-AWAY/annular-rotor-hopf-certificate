"""Exact, outward scalar integration of the parameter-dependent even inverse.

The finite core and mixed/tail data are separately verified inputs, not
numerical eigenvalue estimates. All constants are evaluated in Fraction.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse,json,math

def req(c,s):
    if not c:raise RuntimeError(s)
def ceil(x,d):
    D=10**d;return F(-((-x.numerator*D)//x.denominator),D)
def floor(x,d):
    D=10**d;return F((x.numerator*D)//x.denominator,D)
def nu(s):return (1-s)*F(2,77)+s*F(2,78)
def B(s,j):return math.comb(4,j)*s**j*(1-s)**(4-j)
def avg(s,v):return sum(B(s,j)*v[j] for j in range(5))

def main(a):
    req(not a.out.exists(),'fresh evidence');m=json.loads(a.mixed.read_text(encoding='utf8'));p=json.loads(a.residual.read_text(encoding='utf8'))
    rows=sorted(m['rows'],key=lambda z:z['j']);req([r['j'] for r in rows]==list(range(5)),'mixed path indices')
    aa=[]
    for f in a.cores:
        z=json.loads(f.read_text(encoding='utf8'));req(z['classification']=='VERIFIED_FINITE_SAME_TEST_MAP_AT_BERNSTEIN_PARAMETER_COEFFICIENT' and z['j']==len(aa),'core certificate identity/order');aa.append(F(z['energy_core_lower']))
    bg=[F(r['production_upper']) for r in rows];gg=[F(r['even_mixed_delta_upper']) for r in rows]
    req(len(aa)==5 and aa==sorted(aa,reverse=True) and bg==sorted(bg) and gg==sorted(gg),'Bernstein monotone outward lists')
    # Bernstein expectations of monotone coefficient lists are monotone:
    # derivative=4 sum B^3_j (c_{j+1}-c_j), matching all signs.
    sl,sr=F(a.sl),F(a.sr);N=p['subintervals'];req(0<=sl<sr<=1 and (sl*N).denominator==(sr*N).denominator==1,'aligned interval')
    z0=F(2926024177057,338000000000000);a0=floor(avg(sr,aa),8);b0=floor(nu(sr)-z0-avg(sr,bg),8);g0=ceil(F(11719,10**6)+avg(sr,gg),8)
    kk=F(2251,1000);ds=max(F(x) for x in p['subinterval_residual_upper'][int(sl*N):int(sr*N)]);C=F(21,5)
    # Find maximum rational c in hundred-micro grid; strict square gate.
    cs=[F(k,10**5) for k in range(1,int(min(a0,b0)*10**5)+1) if 4*(a0-F(k,10**5))*(b0-F(k,10**5))>=g0*g0]
    req(cs,'positive tested continuous coercivity');c=max(cs);M=F(math.ceil(kk/c));r=2*M*ds;q=4*M*M*C*ds
    report={'classification':'RIGOROUS_UNIFORM_ORIGINAL_EVEN_INVERSE_AND_STEADY_BALL' if q<1 else 'RIGOROUS_UNIFORM_EVEN_INVERSE_BUT_NEWTON_GATE_NOT_CLOSED',
        's_interval':[str(sl),str(sr)],'Re_interval':[str(2/nu(sl)),str(2/nu(sr))],'Re_display':[float(2/nu(sl)),float(2/nu(sr))],
        'core_lower':str(a0),'tail_lower':str(b0),'mixed_upper':str(g0),'coercivity':str(c),'determinant_slack':str(4*(a0-c)*(b0-c)-g0*g0),
        'test_norm_upper':str(kk),'original_inverse_ceiling':str(M),'uniform_residual_upper':str(ds),'nonlinear_upper':str(C),'steady_radius':str(r),'contraction_upper':str(q),
        'strict_self_map':q<1,'energy_derivative_inverse_at_true_state_upper':str(M/(1-q)) if q<1 else None}
    a.out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8');print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mixed',type=Path,required=True);p.add_argument('--residual',type=Path,required=True);p.add_argument('--cores',type=Path,nargs='+',required=True);p.add_argument('--sl',required=True);p.add_argument('--sr',required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
