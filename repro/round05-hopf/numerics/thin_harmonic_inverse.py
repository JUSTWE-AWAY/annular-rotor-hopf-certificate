"""Verify mixed triangle for a new harmonic using shared symmetric Gram."""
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

def main(a):
    req(not a.out.exists(),'fresh result');p=json.loads((a.design/'status.json').read_text(encoding='utf8'));odd=p['classification']=='VERIFIED_FINITE_ODD_HARMONIC_UNMODIFIED_TEST_CORE';req(odd or p['classification']=='VERIFIED_FINITE_EVEN_HARMONIC_UNMODIFIED_TEST_CORE','unmodified finite core');r=p['rank'];G=np.zeros((r,r),complex);cover=set();rows=0;eg=eh=em2=0.;receipts=[]
    for f in a.shards:
        s=json.loads((f/'status.json').read_text(encoding='utf8'));req(s['classification']=='VALIDATED_THIN_UNMODIFIED_HARMONIC_CORRECTION_GRAM' and s['odd']==odd and s['design_sha256']==p['witness_sha256'] and s['rank']==r,'same harmonic witness');l,h=s['angular_range'];q=set(range(l,h));req(not q.intersection(cover),'disjoint ranges');cover|=q;rows+=s['rows'];fn=f/'gram-thin.npz';req(digest(fn)==s['center_gram_sha256'],'Gram hash');
        with np.load(fn,allow_pickle=False) as x:G,e=csum(G,x['G'])
        eg=fsum(eg,fsum(e,s['gram_roundoff_operator_upper']));eh=fsum(eh,s['high_analytic_quadratic_error_upper']);em2=fsum(em2,fsum(fprod(s['low_map_error_upper'],s['low_map_error_upper']),fprod(s['high_map_error_upper'],s['high_map_error_upper'])));receipts.append({'range':[l,h],'status_sha256':digest(f/'status.json'),'gram_sha256':s['center_gram_sha256']})
    req(cover==set(range(0 if odd else 1,433)) and rows==(43444 if odd else 43134),'complete harmonic rows');em=sqrt_up(em2);z,ps=bound(G,0.);mid=sqrt_up(fsum(fprod(z,z),eg));lin=fsum(mid,em);tot=sqrt_up(fsum(fprod(lin,lin),eh));eps=p['gram_defect_upper'];low=math.nextafter(1-eps,-math.inf);den=math.nextafter(math.sqrt(low),-math.inf);req(F.from_float(den)**2<=F.from_float(low),'energy normalization');corr=ceil_rat(float(up(fprod(tot,p['U_upper'])/den)),8)
    old=json.loads(a.symmetric.read_text(encoding='utf8'));req(old['classification']=='VERIFIED_SEPARATE_SYMMETRIC_AND_THIN_CORRECTION_CONTINUOUS_MIXED_NORMS' and old['odd']==odd,'same parity shared symmetric Gram');s=F(p['s']);g0=F(old['symmetric_upper']);de=[json.loads(x.read_text(encoding='utf8')) for x in a.deriv];gder=max(F(x['odd_mixed_derivative_upper']) for x in de);g=g0+abs(s-F(9,16))*gder+corr
    m=json.loads(a.mixed.read_text(encoding='utf8'));bb=[F(x['production_upper']) for x in m['rows']];b=nu(s)-F(2926024177057,338000000000000)-sum(math.comb(4,j)*s**j*(1-s)**(4-j)*bb[j] for j in range(5));aa=F(p['core_energy_lower']);K=F(p['test_norm_energy_upper']);cs=[F(k,10**5) for k in range(1,int(min(aa,b)*10**5)+1) if 4*(aa-F(k,10**5))*(b-F(k,10**5))>=g*g];sc={'classification':'CONTINUOUS_UNMODIFIED_HARMONIC_INVERSE_AT_APPROXIMATE_BASE' if cs else 'HARMONIC_MIXED_TRIANGLE_GATE_FAILED','a':str(aa),'b':str(b),'g':str(g),'K':str(K),'symmetric_anchor_upper':str(g0),'correction_upper':str(corr),'base_symmetric_change_upper':str(abs(s-F(9,16))*gder)}
    if cs:c=max(cs);sc.update(c=str(c),inverse_ceiling=math.ceil(K/c),determinant_slack=str(4*(aa-c)*(b-c)-g*g))
    out={'classification':'RIGOROUS_THIN_HARMONIC_TRIANGLE_INTEGRATION','odd':odd,'s':str(s),'omega':p['omega'],'design_sha256':p['witness_sha256'],'symmetric_sha256':digest(a.symmetric),'shards':receipts,'psd':ps,'scalar':sc};a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(sc,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--design',type=Path,required=True);p.add_argument('--symmetric',type=Path,required=True);p.add_argument('--mixed',type=Path,required=True);p.add_argument('--deriv',type=Path,nargs=4,required=True);p.add_argument('--shards',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
