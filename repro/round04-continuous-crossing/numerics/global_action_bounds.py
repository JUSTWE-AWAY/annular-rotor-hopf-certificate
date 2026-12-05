"""Fixed-vector operator actions: physical mass dual and base perturbation.

The true-base energy error acts on the fixed smooth q/p through local
weighted gradient/velocity envelopes, not a uniform worst product.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
sys.dont_write_bytecode=True
from global_eigen_residual import trial,mean_norm,pi_bounds,absupper,interval_add,interval_const,interval_mul
from path_rational import digest,req,log8_interval,norm_for_mode,ceil_sqrt,ceil_frac,add,conv
from verify_base_residual import bernstein,bern_leaves,integral_poly,dict_conv,polynomial_interval
from mixed_deviation import logup,root,ceil

def mass_action(q,D,rates,lo,hi,pilo,pihi):
    zsum=F(0);lift=[]
    for part in (0,1):
        rows=q[part];f0=[0,0]+list(rows[0][1]);r=mean_norm(f0,D,lo,hi);zsum+=2*pihi*r
        a={i-1:F(v,D) for i,v in enumerate(f0) if v};p=integral_poly(dict_conv(a,{-1:F(-64,63),1:F(1,63)}),0);g=polynomial_interval(p,lo,hi);lift.append(interval_add(interval_mul((2*pilo,2*pihi),g),interval_const(F(5*rates[part],D))))
        for m,(R,T,_,_) in enumerate(rows[1:],1):
            f=[0,0]+[m*r+i*t for i,(r,t) in enumerate(zip(R,T))];_,u,_=norm_for_mode(m,f,D,lo,hi);zsum+=pihi*u
    zsum+=(absupper(lift[0])**2+absupper(lift[1])**2)/(F(256,63)*pilo)
    tr=F(rates[0]**2+rates[1]**2,D*D)/(F(256,63)*pilo)
    return ceil_sqrt(zsum,15),ceil_sqrt(tr,15)

def envelopes(q,D,depth=6):
    N=1<<depth;B=[0]*N;V=[0]*N;bc=None;deg=len(q[0][0][0])-1
    for part in (0,1):
        for m,(R,T,Rt,Tt) in enumerate(q[part]):
            aa=[2*v for v in Rt];bb=[-u+v+m*r for u,v,r in zip(Tt,T,R)];hh=[-u-v-m*r for u,v,r in zip(Tt,T,R)];ar=[2*v for v in R];at=[2*v for v in T]
            vals=[]
            for a in (aa,bb,hh,ar,at):
                b,d=bernstein(a);req(bc is None or bc==d,'same Bernstein denominator');bc=d;vals.append(bern_leaves(b,depth))
            for i in range(N):B[i]+=max(vals[0][i],vals[1][i])+vals[2][i];V[i]+=max(vals[3][i],vals[4][i])
    den=2*D*bc*(1<<(deg*depth));B=[ceil_frac(F(x,den),15) for x in B];V=[ceil_frac(F(x,den),15) for x in V]
    w={'gradient_even':F(0),'gradient_odd':F(0),'velocity_even':F(0),'velocity_odd':F(0)}
    for j in range(N):
        a,b=1+F(7*j,N),1+F(7*(j+1),N);ll=logup(b/a);o=logup(8/a);t=logup(b);e=min(o,t,t*o/F(2079,1000))
        for k,v in [('gradient',B[j]),('velocity',V[j]**2)]:w[k+'_even']+=ceil_frac(v*ll*e,15);w[k+'_odd']+=ceil_frac(v*ll*o,15)
    return B,V,w

def main(a):
    req(not a.out.exists(),'fresh output');t0=time.perf_counter();d=json.loads(a.witness.read_text(encoding='utf8'));lo,hi=log8_interval(a.log_bits);pilo,pihi=pi_bounds();rec={}
    for lab in ('primal','adjoint'):
        q,D,rr,_=trial(d,lab);m,h=mass_action(q,D,rr,lo,hi,pilo,pihi);print(lab,'mass dual',float(m),flush=True)
        B,V,w=envelopes(q,D);g=root(w['gradient_even']*w['gradient_odd']);v=min(root(w['velocity_even']),root(w['velocity_odd']));c=g+v if lab=='primal' else 2*g
        rec[lab]={'mass_dual_upper':str(m),'trace_form_dual_upper':str(h),'fixed_vector_base_perturbation_constant':str(ceil(c,12)),'weighted_gradient_cells':[str(x) for x in B],
                  'weighted_velocity_cells':[str(x) for x in V],'full_weight_bounds':{k:str(x) for k,x in w.items()}}
    ret={'classification':'RIGOROUS_FIXED_SMOOTH_VECTOR_MASS_AND_BASE_PERTURBATION_ACTION_BOUNDS','s':d['s'],'witness_sha256':digest(a.witness),'bounds':rec,'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(ret,indent=2)+'\n',encoding='utf8');print('PASS actions',d['s'],{k:(v['mass_dual_upper'],v['fixed_vector_base_perturbation_constant']) for k,v in rec.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--witness',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--log-bits',type=int,default=2200);main(p.parse_args())
