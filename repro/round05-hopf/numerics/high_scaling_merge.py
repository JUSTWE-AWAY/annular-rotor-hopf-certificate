"""Close the continuous all-high-frequency inverse with the scaled test family."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import fsum,fprod
from complex_bounds import csum,ceil_rat
from finite_schur import digest
from symmetric_gram_sizing import bound
from path_rational import nu

def read(p):return json.loads(p.read_text(encoding='utf8'))
def main(a):
    req(not a.out.exists(),'fresh result');p=read(a.design/'status.json');sc=read(a.core);old=read(a.anchor);req(sc['classification']=='VERIFIED_FINITE_BERNSTEIN_CORE_FOR_ALL_HIGH_FREQUENCIES' and old['scalar']['classification']=='CONTINUOUS_UNMODIFIED_HARMONIC_INVERSE_AT_APPROXIMATE_BASE' and sc['design_sha256']==old['design_sha256']==p['witness_sha256'],'same verified finite and anchor data');odd=sc['odd'];rank=p['rank'];G=np.zeros((rank,rank),complex);cover=set();rows=0;eg=eh=em2=0.;receipts=[]
    for f in a.shards:
        d=read(f/'status.json');req(d['classification']=='VALIDATED_THIN_HARMONIC_MASS_CORRECTION_GRAM' and d['odd']==odd and d['design_sha256']==p['witness_sha256'] and d['rank']==rank,'same scaled mass witness');l,h=d['angular_range'];q=set(range(l,h));req(not q.intersection(cover),'disjoint ranges');cover|=q;rows+=d['rows'];fn=f/'gram-thin.npz';req(digest(fn)==d['center_gram_sha256'],'Gram hash')
        with np.load(fn,allow_pickle=False) as x:G,e=csum(G,x['G'])
        eg=fsum(eg,fsum(e,d['gram_roundoff_operator_upper']));eh=fsum(eh,d['high_analytic_quadratic_error_upper']);em2=fsum(em2,fsum(fprod(d['low_map_error_upper'],d['low_map_error_upper']),fprod(d['high_map_error_upper'],d['high_map_error_upper'])));receipts.append({'range':[l,h],'status_sha256':digest(f/'status.json'),'gram_sha256':digest(fn)})
    req(cover==set(range(0 if odd else 1,433)) and rows==(43444 if odd else 43134),'complete harmonic rows');em=sqrt_up(em2);z,ps=bound(G,0.);mid=sqrt_up(fsum(fprod(z,z),eg));lin=fsum(mid,em);tot=sqrt_up(fsum(fprod(lin,lin),eh));eps=p['gram_defect_upper'];low=math.nextafter(1-eps,-math.inf);den=math.nextafter(math.sqrt(low),-math.inf);req(F.from_float(den)**2<=F.from_float(low),'energy normalization');corr0=ceil_rat(float(up(fprod(tot,p['U_upper'])/den)),8)
    r=old['scalar'];corr1=F(r['correction_upper']);g=F(r['symmetric_anchor_upper'])+F(r['base_symmetric_change_upper'])+max(corr0,corr1);aa=F(sc['uniform_core_lower']);bb=F(r['b']);K=max(F(1),F(r['K']));cs=[F(j,10**6) for j in range(1,int(min(aa,bb)*10**6)+1) if 4*(aa-F(j,10**6))*(bb-F(j,10**6))>=g*g];s={'classification':'CONTINUOUS_UNMODIFIED_ALL_HIGH_FREQUENCIES_INVERSE_AT_APPROXIMATE_BASE' if cs else 'HIGH_SCALING_CONTINUOUS_MIXED_GATE_FAILED','a':str(aa),'b':str(bb),'g':str(g),'K':str(K),'endpoint_mass_mixed_upper':str(corr0),'endpoint_full_correction_upper':str(corr1)}
    if cs:c=max(cs);s.update(c=str(c),inverse_ceiling=math.ceil(K/c),determinant_slack=str(4*(aa-c)*(bb-c)-g*g))
    o={'classification':'RIGOROUS_HIGH_SCALING_MIXED_GRAM_INTEGRATION','odd':odd,'s':sc['s'],'omega_lower':sc['omega_lower'],'design_sha256':p['witness_sha256'],'core_sha256':digest(a.core),'anchor_sha256':digest(a.anchor),'shards':receipts,'mass_psd':ps,'scalar':s};a.out.write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print(s,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();
    for n in ('design','core','anchor','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--shards',type=Path,nargs=3,required=True);main(p.parse_args())
