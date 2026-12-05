"""Exact dyadic evaluation of a quartic Bernstein path and residual nodes."""
from fractions import Fraction as F
from pathlib import Path
import argparse,hashlib,json,math,sys,time
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'round02-continuum'/'numerics'))
sys.path.insert(0,str(ROOT/'round03-inverse'/'inputs'))
from verify_base_residual import reconstruct as frozen_reconstruct, residual_coefficients, norm_for_mode, log8_interval, ceil_sqrt, ceil_frac, test_direct_residual, req, add,scale,conv,pad,horner,eval_deriv

def reconstruct(d):
    """Same exact recurrence/wall checks, with an explicitly enlarged M cap."""
    if d['M']<=160 and d['coefficient_bits']<=100:return frozen_reconstruct(d)
    req(d['basis']=='integrated-legendre-in-physical-r-v1' and d['R']==8,'fixed basis/model')
    M,N,bits=[d[k] for k in ('M','N','coefficient_bits')];zz=d['coefficients']
    req(all(type(v) is int for v in (M,N,bits)) and 1<=M<=256 and 2<=N<=120 and 1<=bits<=200,'extended dimensions')
    req(len(zz)==M and all(len(row)==N and all(type(v) is int for v in row) for row in zz),'integer path coefficients')
    x=[F(-9,7),F(2,7)];p=[[F(1)],x]
    for k in range(1,N+3):p.append(add(scale(conv(x,p[k]),F(2*k+1,k+1)),scale(p[k-1],F(-k,k+1))))
    deg=N+3;bs=[]
    for k in range(2,N+2):
        a,b=F(1,(2*k+1)*(2*k+3)),F(1,(2*k+1)*(2*k-1));q=pad(add(add(scale(p[k+2],a),scale(p[k],-a-b)),scale(p[k-2],b)),deg+1)
        req(horner(q,1)==horner(q,8)==eval_deriv(q,1)==eval_deriv(q,8)==0,'exact clamped basis');bs.append(q)
    s=[F(-1,7),F(1,7)];lift=pad(add(scale(conv(s,s),17),scale(conv(conv(s,s),s),-9)),deg+1)
    D0=math.lcm(*(v.denominator for row in bs+[lift] for v in row));bi=[[int(v*D0) for v in row] for row in bs];li=[int(v*D0) for v in lift];D=D0<<bits;ps=[]
    for m,row in enumerate(zz,1):
        q=[sum(z*v[i] for z,v in zip(row,bi)) for i in range(deg+1)]
        if m==1:q=[v+(w<<bits) for v,w in zip(q,li)]
        req(horner(q,1)==eval_deriv(q,1)==0 and horner(q,8)==(8*D if m==1 else 0) and eval_deriv(q,8)==(D if m==1 else 0),'exact physical wall traces');ps.append(q)
    return ps,D

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def nu(s):return (1-s)*F(2,77)+s*F(2,78)

def validate_path(d):
    req(d['degree']==4 and d['viscosity_endpoints']==['2/77','1/39'] and d['basis']=='integrated-legendre-in-physical-r-v1' and d['R']==8,'fixed quartic path/model')
    req(0<d['M']<=256 and 2<=d['N']<=120 and isinstance(d['coefficient_bits'],int),'witness dimensions')
    z=d['bernstein_coefficients'];req(len(z)==5 and all(len(v)==d['M'] and all(len(w)==d['N'] and all(type(t) is int for t in w) for w in v) for v in z),'integer Bernstein witness')

def primitive(d,z,bits,s):
    v=nu(s)
    return dict(classification='EXACT_EVALUATED_DYADIC_PATH_INPUT',basis=d['basis'],R=8,interface='5/2',M=d['M'],N=d['N'],
      nu_numerator=v.numerator,nu_denominator=v.denominator,coefficient_bits=bits,coefficients=z)

def at(d,s):
    validate_path(d);req(0<=s<=1 and s.denominator&(s.denominator-1)==0,'dyadic node')
    a,b=s.numerator,s.denominator;k=4;v=d['bernstein_coefficients'];w=[math.comb(k,i)*a**i*(b-a)**(k-i) for i in range(k+1)]
    z=[[sum(w[i]*v[i][m][n] for i in range(k+1)) for n in range(d['N'])] for m in range(d['M'])]
    bits=d['coefficient_bits']+4*(b.bit_length()-1);return primitive(d,z,bits,s)

def bern(d,j):
    validate_path(d);req(0<=j<=4,'Bernstein index');return primitive(d,d['bernstein_coefficients'][j],d['coefficient_bits'],F(j,4))

def verify_node(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True)
    path=json.loads(a.path.read_text(encoding='utf8'));s=F(a.j,8);u=at(path,s);f=a.out/'witness.json'
    f.write_text(json.dumps(u,separators=(',',':'))+'\n',encoding='utf8');test_direct_residual()
    ps,D=reconstruct(u);cc,S=residual_coefficients(ps,D,nu(s),packed=True);lo,hi=log8_interval(a.log_bits)
    vals=[]
    for m,c in enumerate(cc,1):
        x,y,w=norm_for_mode(m,c,S,lo,hi);vals.append(y)
        if m%40==0:print('s',s,'mode',m,'squared residual',float(sum(vals)),flush=True)
    sq=F(22,7)*sum(vals);res=ceil_sqrt(sq,18)
    out=dict(classification='EXACT_CONTINUOUS_RESIDUAL_OF_ONE_PARAMETRIC_PATH_NODE',s=str(s),nu=str(nu(s)),path_sha256=digest(a.path),witness_sha256=digest(f),
       residual_upper=str(res),residual_square_upper=str(ceil_frac(sq,30)),per_mode_upper=[str(ceil_frac(v,35)) for v in vals],log_bits=a.log_bits,elapsed_seconds=time.perf_counter()-t0)
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS',s,'residual upper',float(res),'elapsed',out['elapsed_seconds'],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--path',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--j',type=int,required=True);p.add_argument('--log-bits',type=int,default=800);a=p.parse_args();req(0<=a.j<=8,'sample index');verify_node(a)

if __name__=='__main__':main()
