"""Continuous complete phase mixed Gram, no finite test correction."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import kernel,frob,fsum,fprod
from complex_bounds import cf,cmul,csum
from finite_schur import digest
from odd_mixed_gram import extended,all_data,kernel0
from phase_force import source
from thin_harmonic_correction import gram_chunked

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh result');a.out.mkdir(parents=True);d=json.loads(a.layout.read_text(encoding='utf8'));sd=json.loads(a.sine_layout.read_text(encoding='utf8'));lh=digest(a.layout);sh=digest(a.sine_layout);req(sd['layout_sha256']==lh,'layout shape');p=json.loads(a.design.read_text(encoding='utf8'));req(p['classification']=='VERIFIED_FINITE_SCALAR_PHASE_COERCIVITY_CORE' and p['layout_sha256']==lh,'phase core identity');odd=p['odd'];s,om,g=map(F,(p['s'],p['omega'],p['gamma']));req((0 if odd else 1)<=a.start<a.stop<=433,'angular coverage');nc=len(d['cells']);N=d['dimension']+nc*int(odd);modes,_=extended(sd);modes=modes[a.start:a.stop];out=np.arange(a.start,a.stop);r0=modes[0]['segments'][0]['row0'];r1=modes[-1]['segments'][-1]['row1'];qnum=r1-r0;req(qnum>0,'low rows');DL=np.zeros((qnum,N),complex);GH=np.zeros((N,N),complex);shape,geoms,mean,dev,_=all_data(a,lh,sh);loerr=lo_agg=hierr=hi_agg=gramerr=analytic=0.
    for i in range(nc):
        with np.load(shape[i],allow_pickle=False) as z,np.load(geoms[i],allow_pickle=False) as gz,np.load(mean[i],allow_pickle=False) as mg:
            ix,f,fe,ab=source(out,z,mg,[x[i] for x in dev],s,om,g,odd);wh=[];le=lc=km=md=0.
            for j,mo in enumerate(modes):
                m=mo['m'];seg=next(x for x in mo['segments'] if x['start']<=i<x['stop']);wh.append(seg['high_scale']);
                if not seg['J']:continue
                A,B,ka,kb,qf=(kernel0(seg,gz) if m==0 else kernel(m,seg,gz));F0=f[j,0];F1=f[j,1];a0,e0=cmul(A[0],F0);a1,e1=cmul(B[0],F1);v,e2=csum(a0,a1);md=fsum(md,cf(v));e=fsum(fsum(e0,e1),e2);e=fsum(e,fsum(fprod(frob(A[1]),cf(F0)),fprod(frob(B[1]),cf(F1))));le=fsum(le,e);K=frob(np.concatenate((absup(A[0],A[1]),absup(B[0],B[1])),axis=1));km=max(km,K);lc=fsum(lc,fprod(qf,fsum(fprod(frob(ka),frob(ab[j,0])),fprod(frob(kb),frob(ab[j,1])))));DL[seg['row0']-r0:seg['row1']-r0,ix]+=v
            loerr=fsum(loerr,fsum(fsum(le,lc),fprod(km,fe)));lo_agg=fsum(lo_agg,md);wh=np.asarray(wh);w=pm(wh[:,None],gz['wmass_upper'][None,:]);fw=(f*w[:,None,:,None]).reshape(-1,len(ix));he=fsum(fprod(float(np.max(w)),fe),fsum(fprod(2.**-49,cf(fw)),fprod(FLOOR,4*fw.size)));hierr=fsum(hierr,he);gg,e=gram_chunked(fw);gramerr=fsum(gramerr,e);hi_agg=fsum(hi_agg,cf(gg));GH[np.ix_(ix,ix)]+=gg;qf,rmax,sqp=map(float,gz['analytic_scalars']);a0=frob(pm(ab,wh[:,None,None]));analytic=fsum(analytic,fprod(qf,fprod(fprod(sqp,sqp),fprod(fprod(rmax,rmax),fprod(a0,a0)))));
        if i%16==15 or i==nc-1:print('phase mixed',a.start,a.stop,i,loerr,hierr,flush=True)
    loerr=fsum(loerr,fsum(fprod(4*gamma(nc+2),lo_agg),fprod(FLOOR,4*DL.size*nc)));gramerr=fsum(gramerr,fsum(fprod(4*gamma(nc+2),hi_agg),fprod(FLOOR,4*GH.size*nc)));GL,e=gram_chunked(DL);gramerr=fsum(gramerr,e);gg,e=csum(GL,GH);gramerr=fsum(gramerr,e);f=a.out/'gram-center.npz';np.savez_compressed(f,G=gg)
    o={'classification':'VALIDATED_DIRECT_PHASE_CONTINUOUS_MIXED_GRAM','odd':odd,'design_sha256':digest(a.design),'angular_range':[a.start,a.stop],'rows':qnum,'layout_sha256':lh,'sine_layout_sha256':sh,'low_map_error_upper':loerr,'high_map_error_upper':hierr,'gram_roundoff_operator_upper':gramerr,'high_analytic_quadratic_error_upper':analytic,'center_gram_sha256':digest(f),'elapsed_seconds':time.perf_counter()-t0};(a.out/'status.json').write_text(json.dumps(o,indent=2)+'\n',encoding='utf8');print('PASS phase mixed',a.start,a.stop,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--layout',type=Path,required=True);p.add_argument('--sine-layout',type=Path,required=True);p.add_argument('--old-runs',type=Path,required=True);p.add_argument('--mean',type=Path,required=True);p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--start',type=int,required=True);p.add_argument('--stop',type=int,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
