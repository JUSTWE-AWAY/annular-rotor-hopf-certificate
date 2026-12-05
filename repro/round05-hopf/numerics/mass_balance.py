"""A joint real-production/mass inequality for every frequency.

For t>0 and 0<d<1, use beta=t/(1-d) and exact mass positivity
 M(x+y)>= (1-d) M(x)-(1/d-1) M(y).
The existing exact symmetric mixed-response norm then suffices. This
avoids any upper cut on frequency in the finite test itself.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from finite_schur import digest,rational_ball
from cert_sine_gram import fsum,fprod
from complex_bounds import floor_rat
from odd_design import load
from path_rational import nu

def read(p):return json.loads(p.read_text(encoding='utf8'))

def matrices(a,s):
    old=read(a.old_status);N=read(a.layout)['dimension'];eps=old['energy_gram_defect_upper'];z=np.load(a.old,allow_pickle=False)
    if a.odd:
        G,C,M,H,eta,T,st=load(argparse.Namespace(odd=a.mass.parent,dev=a.dev),s);eps=max(eps,st['mean_gram_defect_upper']);L=plus(plus(C,times(G,rational_ball(nu(s)))),times(H,rational_ball(F(1,5))))
    else:
        G=(z['G'],z['Gr']);C=(z['C'],z['Cr']);m=np.load(a.mass,allow_pickle=False);M=(m['M'][:N,:N],m['Mr'][:N,:N]);
        for j,f in enumerate(a.dev):
            st=read(f/'status.json');req(st['deviation_index']==j and st['parity']=='even' and st['normalized_sha256']==digest(f/'normalized.npz'),'even delta identity');w=math.comb(4,j)*s**j*(1-s)**(4-j)
            with np.load(f/'normalized.npz',allow_pickle=False) as z0:C=plus(C,times((z0['C'],z0['Cr']),rational_ball(w)))
        L=plus(C,times(G,rational_ball(nu(s))))
    return L,M,eps

def main(a):
    req(not a.out.exists(),'fresh result');s=F(a.s);p=read(a.symmetric);req(p['odd']==a.odd,'correct symmetric parity');g0=F(p['symmetric_upper']);gder=max(F(read(x)['odd_mixed_derivative_upper']) for x in a.deriv);g=g0+abs(s-F(9,16))*gder;rows=read(a.mixed)['rows'];prod=F(2926024177057,338000000000000)+sum(math.comb(4,j)*s**j*(1-s)**(4-j)*F(x['production_upper']) for j,x in enumerate(rows));mQ=F(read(a.constants)['mass_tail_upper']);L,M,eps=matrices(a,s);hs=(L[0]+L[0].T)*.5
    tests=[];chosen=[]
    for t in map(F,('1/50','1/25','3/50','2/25','1/10','3/25','3/20','1/5','1/4','3/10','2/5','3/5')):
        x=float(la.eigvalsh(hs+float(t)*M[0],subset_by_index=[0,0],check_finite=False)[0]);aa=x/(1+eps);base=[]
        for d in map(F,('1/4','3/10','7/20','2/5','9/20','1/2','11/20','3/5','13/20','7/10','3/4','4/5')):
            beta=t/(1-d);b=nu(s)-prod-t*mQ/d;c=(aa+float(b)-math.sqrt((aa-float(b))**2+float(g)**2))/2
            if c>0:base.append((float(beta)/c,t,d,c,aa,float(b)))
        print('mass balance t',float(t),'finite eigen',aa,'best',min(base) if base else None,flush=True);tests.extend(base)
    tests.sort();req(tests,'floating phase mass balance has positive candidate')
    for score,t,d,c0,aa,bb in tests[:15]:
        A=plus(L,times(M,rational_ball(t)));target=math.floor((aa-1.e-5)*1.e6)/1.e6
        try:k,rec=psd_lower(A,target)
        except la.LinAlgError:continue
        aa=F(math.floor(F.from_float(math.nextafter(k/float(pa(1.,eps)),-math.inf))*10**8),10**8);b=nu(s)-prod-t*mQ/d;beta=t/(1-d);cc=[F(j,10**6) for j in range(1,int(min(aa,b)*10**6)+1) if 4*(aa-F(j,10**6))*(b-F(j,10**6))>=g*g]
        if cc:
            c=max(cc);row={'t':str(t),'mass_split':str(d),'beta':str(beta),'approximate_base_gamma':str(c),'ratio_beta_gamma':str(beta/c),'core_lower':str(aa),'tail_lower':str(b),'mixed_upper':str(g),'determinant_slack':str(4*(aa-c)*(b-c)-g*g),'core_PSD':rec};chosen.append(row);break
    out={'classification':'RIGOROUS_MASS_ENERGY_BALANCE_AT_EXACT_M160_APPROXIMATE_BASE' if chosen else 'MASS_ENERGY_GATE_FAILED','odd':a.odd,'s':str(s),'source_sha256':{k:digest(getattr(a,k)) for k in ('symmetric','mixed','constants','layout','old_status')},'chosen':chosen,'floating_best':[list(map(str,x)) for x in tests[:20]]};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('mass balance',chosen,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('layout','old','old-status','mass','symmetric','mixed','constants','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--deriv',type=Path,nargs=4,required=True);p.add_argument('--s',default='594021/1048576');p.add_argument('--odd',action='store_true');main(p.parse_args())
