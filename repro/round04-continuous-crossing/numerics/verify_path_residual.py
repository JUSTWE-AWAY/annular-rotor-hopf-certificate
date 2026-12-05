"""Exact interpolation bound for the continuous residual along a quartic path.

The vector residual has degree <=8 in the fixed Hilbert dual; the scalar
Lagrange polynomials reproduce it exactly. Rational Bernstein bounds on
each subinterval control the weighted sum of the certified node norms.
"""
from fractions import Fraction as F
from pathlib import Path
import argparse,hashlib,json,math,time,sys
sys.dont_write_bytecode=True
from path_rational import at,digest,req,nu

def mul(a,b):
    o=[F(0)]*(len(a)+len(b)-1)
    for j,p in enumerate(a):
        for k,q in enumerate(b):o[j+k]+=p*q
    return o

def evalp(p,x):return sum(c*x**i for i,c in enumerate(p))

def lagrange(nodes):
    out=[]
    for j,a in enumerate(nodes):
        q=[F(1)];div=F(1)
        for i,b in enumerate(nodes):
            if i!=j:q=mul(q,[-b,F(1)]);div*=a-b
        q=[x/div for x in q];req(all(evalp(q,b)==(i==j) for i,b in enumerate(nodes)),'Lagrange interpolation exact');out.append(q)
    return out

def abs_on(p,a,b):
    n=len(p)-1;h=b-a
    t=[h**j*sum(p[i]*math.comb(i,j)*a**(i-j) for i in range(j,n+1)) for j in range(n+1)]
    beta=[sum(t[j]*F(math.comb(k,j),math.comb(n,j)) for j in range(k+1)) for k in range(n+1)]
    req(beta[0]==evalp(p,a) and beta[-1]==evalp(p,b),'interval Bernstein endpoints')
    return max(map(abs,beta))

def ceil_frac(x,d=18):
    n=10**d;return F(-((-x.numerator*n)//x.denominator),n)

def main(a):
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();d=json.loads(a.path.read_text(encoding='utf8'));sha=digest(a.path)
    rr=[];nodes=[];bounds=[]
    for f in a.nodes:
        r=json.loads((f/'status.json').read_text(encoding='utf8'));s=F(r['s']);req(r['classification']=='EXACT_CONTINUOUS_RESIDUAL_OF_ONE_PARAMETRIC_PATH_NODE' and r['path_sha256']==sha and F(r['nu'])==nu(s),'bound path node identity')
        w=f/'witness.json';req(digest(w)==r['witness_sha256'] and json.loads(w.read_text(encoding='utf8'))==at(d,s),'exact evaluated witness identity')
        nodes.append(s);bounds.append(F(r['residual_upper']));rr.append({'s':str(s),'status_sha256':digest(f/'status.json'),'d':str(bounds[-1])})
    req(len(nodes)==9 and nodes==sorted(set(nodes)) and nodes[0]==0 and nodes[-1]==1,'degree 8 exhaustive distinct nodes')
    pp=lagrange(nodes);dp=[[i*p[i] for i in range(1,len(p))] for p in pp];k=a.intervals;v=[];leb=[];der=[]
    for i in range(k):
        l,u=F(i,k),F(i+1,k);z=[abs_on(p,l,u) for p in pp]
        v.append(sum(x*y for x,y in zip(z,bounds)));leb.append(sum(z));der.append(sum(abs_on(p,l,u)*y for p,y in zip(dp,bounds)))
    result={'classification':'UNIFORM_RIGOROUS_CONTINUOUS_RESIDUAL_OF_FIXED_QUARTIC_APPROXIMATE_PATH','path_sha256':sha,'polynomial_degree':8,'nodes':rr,
         'subintervals':k,'uniform_residual_upper':str(ceil_frac(max(v))),'lebesgue_constant_upper':str(ceil_frac(max(leb),12)),
         'subinterval_residual_upper':[str(ceil_frac(x)) for x in v],'subinterval_derivative_residual_upper':[str(ceil_frac(x)) for x in der],'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print('PASS',result['uniform_residual_upper'],result['lebesgue_constant_upper'],float(max(v)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--path',type=Path,required=True);p.add_argument('--nodes',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--intervals',type=int,default=128);main(p.parse_args())
