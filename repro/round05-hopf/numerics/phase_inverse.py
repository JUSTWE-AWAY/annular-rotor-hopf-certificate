"""Global frequency-monotone coercivity from complete direct phase Gram."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,math
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import fsum,fprod
from complex_bounds import cmul,csum,herm,ceil_rat
from certify_odd_inverse import acc2
from symmetric_gram_sizing import bound
from finite_schur import digest
from normalize_pencil import get_blocks
from path_rational import nu

def read(p):return json.loads(p.read_text(encoding='utf8'))
def main(a):
    req(not a.out.exists(),'fresh result');p=read(a.core);odd=p['odd'];s,om,gamma=map(F,(p['s'],p['omega'],p['gamma']));layout=read(a.layout);N=layout['dimension']+len(layout['cells'])*int(odd);old=np.load(a.old,allow_pickle=False);blocks=get_blocks(layout,old)
    if odd:
        with np.load(a.mass,allow_pickle=False) as v:blocks.append((np.arange(layout['dimension'],N),v['Tmean']))
    G=np.zeros((N,N),complex);cover=set();rows=0;eg=eh=em2=0;receipts=[]
    for f in a.shards:
        st=read(f/'status.json');req(st['classification']=='VALIDATED_DIRECT_PHASE_CONTINUOUS_MIXED_GRAM' and st['design_sha256']==digest(a.core) and st['odd']==odd,'same phase');l,h=st['angular_range'];q=set(range(l,h));req(not q.intersection(cover),'disjoint');cover|=q;rows+=st['rows'];fn=f/'gram-center.npz';req(digest(fn)==st['center_gram_sha256'],'matrix SHA')
        with np.load(fn,allow_pickle=False) as z:G,e=csum(G,z['G'])
        eg=fsum(eg,fsum(e,st['gram_roundoff_operator_upper']));eh=fsum(eh,st['high_analytic_quadratic_error_upper']);em2=fsum(em2,fsum(fprod(st['low_map_error_upper'],st['low_map_error_upper']),fprod(st['high_map_error_upper'],st['high_map_error_upper'])));receipts.append({'status_sha256':digest(f/'status.json'),'gram_sha256':digest(fn)})
    req(cover==set(range(0 if odd else 1,433)) and rows==(43444 if odd else 43134),'all rows');T=p['raw_transform_norm_gross_upper'];er=[];ec=[]
    for ids,A in blocks:G[ids],e=cmul(A.T,G[ids]);er.append(e)
    for ids,A in blocks:G[:,ids],e=cmul(G[:,ids],A);ec.append(e)
    G,e=herm(G);et=fsum(fsum(fprod(acc2(er),T),acc2(ec)),e);z,ps=bound(G,et);del G;em=sqrt_up(em2);mid=sqrt_up(fsum(fprod(z,z),fprod(eg,fprod(T,T))));lin=fsum(mid,fprod(em,T));tot=sqrt_up(fsum(fprod(lin,lin),fprod(eh,fprod(T,T))));low=math.nextafter(1-p['gram_defect_upper'],-math.inf);den=math.nextafter(math.sqrt(low),-math.inf);req(F.from_float(den)**2<=F.from_float(low),'outward energy conversion');g=ceil_rat(float(up(tot/den)),8)
    bulk=read(a.mixed);bb=[F(x['production_upper']) for x in bulk['rows']];prod=F(2926024177057,338000000000000)+sum(math.comb(4,j)*s**j*(1-s)**(4-j)*bb[j] for j in range(5));e=read(a.envelope);req(e['s']==p['s'] and e['layout_sha256']==p['layout_sha256'],'same exact base envelope');tailC=F(e['tail_weak_adjoint_action_upper']);a0=F(p['energy_core_lower']);b=nu(s)-prod-gamma*tailC;cs=[F(j,10**6) for j in range(1,int(min(a0,b)*10**6)+1) if 4*(a0-F(j,10**6))*(b-F(j,10**6))>=g*g];sc={'classification':'APPROXIMATE_BASE_CONTINUOUS_ALL_HIGH_FREQUENCY_COERCIVITY' if cs else 'DIRECT_PHASE_JOINT_GATE_FAILED','a':str(a0),'b':str(b),'g':str(g),'frequency_lower':str(om),'gamma':str(gamma)}
    if cs:c=max(cs);sc.update(c=str(c),determinant_slack=str(4*(a0-c)*(b-c)-g*g))
    out={'classification':'RIGOROUS_DIRECT_PHASE_MIXED_GRAM_INTEGRATION','odd':odd,'s':str(s),'core_sha256':digest(a.core),'shards':receipts,'mixed_psd':ps,'scalar':sc};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(sc,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('core','layout','old','mass','mixed','envelope','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--shards',type=Path,nargs='+',required=True);main(p.parse_args())
