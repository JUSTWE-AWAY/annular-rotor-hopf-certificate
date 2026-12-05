"""Exact radial/angular vector envelopes of the fixed complex eigenfunctions.

Unlike the simple triangle envelope, all components share the same exact
Bernstein angular sample and the sum of their squares; a rational angular
Lipschitz allowance covers the missed angles. Integer dot overflow is
checked. This tightens the fixed-vector operator actions in Hopf errors.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'))
from path_rational import digest,req,ceil_frac
from global_eigen_residual import trial
from verify_base_residual import bernstein,bern_leaf_vectors
from mixed_deviation import logup,root

IMAX=np.iinfo(np.int64).max
def near(a,b):
    q,r=divmod(a,b);return q+int(2*r>=b)

def trig(M,n,T):
    C=np.zeros((M+1,2*(n+1)),np.int64);S=C.copy();C[0]=T
    for j in range(n+1):
        a=n*n-j*j;b=2*n*j;d=n*n+j*j;req(a*a+b*b==d*d,'unit circle rational point');u,v,h=1,0,1
        for m in range(1,M+1):
            u,v=u*a-v*b,u*b+v*a;h*=d;c,t=near(u*T,h),near(v*T,h);sg=-1 if m%2 else 1;C[m,2*j]=c;S[m,2*j]=t;C[m,2*j+1]=sg*c;S[m,2*j+1]=-sg*t
    return C,S

def group(q,kind,even=False):
    arr=[]
    for part in (0,1):
        if even and kind=='velocity':
            arr.extend([([r[0] for r in q[part]],'cos'),([r[1] for r in q[part]],'sin')])
        elif even and kind=='strain':
            arr.extend([([[2*x for x in r[2]] for r in q[part]],'cos'),([[x-y-m*z for x,y,z in zip(r[3],r[1],r[0])] for m,r in enumerate(q[part])],'sin')])
        elif kind=='velocity':
            arr.extend([([r[0] for r in q[part]],'sin'),([[-v for v in r[1]] for r in q[part]],'cos')])
        elif kind=='gradient':
            arr.extend([([r[2] for r in q[part]],'sin'),([[-v for v in r[3]] for r in q[part]],'cos'),
                        ([[m*x+y for x,y in zip(r[0],r[1])] for m,r in enumerate(q[part])],'cos'),([[m*y+x for x,y in zip(r[0],r[1])] for m,r in enumerate(q[part])],'sin')])
        else:
            arr.extend([([[2*x for x in r[2]] for r in q[part]],'sin'),([[-x+y+m*z for x,y,z in zip(r[3],r[1],r[0])] for m,r in enumerate(q[part])],'cos')])
    return arr

def envelope(q,D,kind,depth,steps,B,T,even=False):
    M=len(q[0])-1;nc=1<<depth;nb=len(q[0][0][0]);deg=nb-1;C,S=trig(M,steps,T);rows=nc*nb;ncomp=2*2 if kind!='gradient' else 4*2;zsq=np.zeros((rows,C.shape[1]),np.int64);sum_a=np.zeros(rows,np.int64);sum_m=np.zeros(rows,np.int64);ms=np.arange(M+1,dtype=np.int64)
    for pol,which in group(q,kind,even):
        A=np.zeros((rows,M+1),np.int64)
        for m,p in enumerate(pol):
            z,bb=bernstein(p);v=bern_leaf_vectors(z,depth);den=D*bb*(1<<(deg*depth));x=[near(c*B,den) for row in v for c in row];req(len(x)==rows and max(map(abs,x))<IMAX//8,'exact radial dyadic magnitude');A[:,m]=x
        A0=np.abs(A);mx=int(A0.max());req(mx*(M+1)*T<IMAX//4 and mx*(M+1)*(M+1)*ncomp<IMAX//4,'checked dot and derivative integer range')
        X=C if which=='cos' else S;req(int(np.max(np.abs(X)))<=T,'trig range');u=A@X;req(int(np.max(np.abs(u)))+T<IMAX//2,'integer dot magnitude');v=(np.abs(u)+(T-1))//T;req(int(v.max())<=math.isqrt(IMAX//ncomp),'squared norm overflow');zsq+=v*v;sum_a+=np.sum(A0,axis=1);sum_m+=np.sum(A0*ms,axis=1)
    z=np.max(zsq.reshape(nc,nb,-1),axis=(1,2));sa=np.max(sum_a.reshape(nc,nb),axis=1);sm=np.max(sum_m.reshape(nc,nb),axis=1);out=[]
    for x,y,v in zip(z,sa,sm):
        k=math.isqrt(int(x));k+=int(k*k<int(x));r=F(k,B)+F(ncomp*(M+1),2*B)+F(int(y),2*B*T)+(F(int(v),B)+F(ncomp*M*(M+1),4*B))/steps
        if kind=='strain':r*=F(71,100) # sqrt(2)/2 < .71; physical Frobenius
        out.append(ceil_frac(r,15))
    return out

def full(weights,square=False):
    N=len(weights);a=b=F(0)
    for j,v in enumerate(weights):
        l,r=1+F(7*j,N),1+F(7*(j+1),N);h=logup(r/l);o=logup(8/l);t=logup(r);e=min(t,o,t*o/F(2079,1000));x=v*v if square else v
        a+=ceil_frac(x*h*e,15);b+=ceil_frac(x*h*o,15)
    return a,b

def main(a):
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();w=json.loads(a.witness.read_text(encoding='utf8'));q,D,_,_=trial(w,a.which);B=1<<20;T=1<<24;kind=['velocity','gradient'] if a.which=='primal' else ['strain'];r={}
    for k in kind:
        v=envelope(q,D,k,a.depth,a.steps,B,T);e,o=full(v,k=='velocity');r[k]={'cell_upper':[str(x) for x in v],'even_weight_upper':str(e),'odd_weight_upper':str(o)};print(a.which,k,float(e),float(o),flush=True)
    if a.which=='primal':c=root(F(r['gradient']['even_weight_upper'])*F(r['gradient']['odd_weight_upper']))+min(root(F(r['velocity']['even_weight_upper'])),root(F(r['velocity']['odd_weight_upper'])))
    else:c=2*root(F(r['strain']['even_weight_upper'])*F(r['strain']['odd_weight_upper']))
    out={'classification':'RIGOROUS_REFINED_COMPLEX_VECTOR_ANGULAR_RADIAL_ACTION_ENVELOPE','which':a.which,'witness_sha256':digest(a.witness),'s':w['s'],'depth':a.depth,'angle_steps':a.steps,'bounds':r,'operator_action_upper':str(ceil_frac(c,12)),'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS refined action envelope',a.which,float(c),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--witness',type=Path,required=True);p.add_argument('--which',choices=['primal','adjoint'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--depth',type=int,default=5);p.add_argument('--steps',type=int,default=128);main(p.parse_args())
