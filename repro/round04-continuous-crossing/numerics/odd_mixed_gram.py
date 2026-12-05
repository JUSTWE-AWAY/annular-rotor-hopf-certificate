"""Strict complex augmented Gram of the continuous odd mixed tail.

All 433 output orders (0..432) are covered by disjoint shards. Positive
orders 1..416 reuse the frozen simply-supported sine geometry, the mean
uses Dirichlet H1 sine modes on every fine cell, and 417..432 use the
coarse angular mass upper with no low radial modes. The analytic radial
infinite remainder is accounted for, never discretized away.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from cert_sine_gram import kernel,source_files,fsum,fprod,frob
from complex_bounds import cf,cmul,csum
from finite_schur import digest,rational_ball
from odd_force import source
from mixed_deviation import logup
from pencil_cells import directory_index

def dn(x):return np.nextafter(x,-np.inf)

def rational_upper(q):
    x=float(q);x=math.nextafter(x,math.inf);req(F.from_float(x)>=q,'positive rational upper');return x

def sqrt2_ball():
    m=math.sqrt(2.);l=math.nextafter(m,-math.inf);u=math.nextafter(m,math.inf);req(F.from_float(l)**2<=2<=F.from_float(u)**2,'sqrt2 enclosure')
    return m,math.nextafter(max(m-l,u-m),math.inf)

def minv(qm,qr):
    ql=dn(qm-qr);qu=up(qm+qr);req(np.all(ql>0),'mean positive frequencies')
    lo=dn(dn(ql*ql)+1);hi=pa(pm(qu,qu),1.)
    dl=dn(1/up(np.sqrt(hi)));dh=up(1/dn(np.sqrt(lo)))
    for _ in range(8):
        bad=pm(pm(dl,dl),hi)>1;dl=np.where(bad,dn(dl),dl);bad2=dn(dn(dh*dh)*lo)<1;dh=np.where(bad2,up(dh),dh)
        if not np.any(bad) and not np.any(bad2):break
    req(np.all(pm(pm(dl,dl),hi)<=1.) and np.all(dn(dn(dh*dh)*lo)>=1.),'mean certified reciprocal root')
    m=1/np.sqrt(qm*qm+1);rad=up(np.maximum(m-dl,dh-m));req(np.all(dl<=m) and np.all(m<=dh),'mean inv sqrt ball')
    return (m,rad),qu,dh

def kernel0(seg,z):
    J=seg['J'];i,j=seg['start'],seg['stop'];p=f'g{i}_{j}_';qm=z[p+'q_mid'][:J];qr=z[p+'q_rad'][:J];iv,qu,iu=minv(qm,qr)
    sc=z[p+'scale'];scb=(float(sc[0]),float(sc[1]));sq=sqrt2_ball();su=float(pa(*scb));s2=float(pa(*sq))
    sin=(z[p+'sin_mid'][:J],z[p+'sin_rad'][:J]);w=(z['w_mid'][None,:],z['w_rad'][None,:]);fac=times(times((iv[0][:,None],iv[1][:,None]),scb),sq)
    B=times(times(sin,fac),w);A=(np.zeros_like(B[0]),np.zeros_like(B[1]));qfactor,rmax,sqp=z['analytic_scalars'];eu=z[p+'exp_upper'][:J]
    kb=pm(pm(pm(pm(su,s2),iu),eu),pm(sqp,rmax));ka=np.zeros_like(kb)
    return A,B,ka,kb,float(qfactor)

def extended(sd):
    nc=len(sd['cells']);row=0;mean=[];J=5
    for i,(l,r,m) in enumerate(sd['cells']):
        h=logup(F(r)/F(l));omega=(J+1)*F(157,50)/h;high=sqrt_up(rational_upper(2/(omega*omega+1)))
        req(sd['geometry'][f'{i}:{i+1}']>=J,'mean interval has frozen geometry')
        mean.append(dict(start=i,stop=i+1,J=J,row0=row,row1=row+J,high_scale=high));row+=J
    shift=row;modes=[dict(m=0,segments=mean)];
    for mo in sd['modes']:
        ss=[{**seg,'row0':seg['row0']+shift,'row1':seg['row1']+shift} for seg in mo['segments']];modes.append(dict(m=mo['m'],segments=ss));row=ss[-1]['row1']
    for m in range(sd['mmax']+1,433):
        modes.append(dict(m=m,segments=[dict(start=0,stop=nc,J=0,row0=row,row1=row,high_scale=rational_upper(F(1,m-1)))]))
    req([v['m'] for v in modes]==list(range(433)),'all output orders')
    return modes,row

def all_data(a,lh,sh):
    shape=directory_index(a.old_runs,lh);geoms,_=source_files(a.old_runs,'sine-geometry-*','VALIDATED_SINE_GEOMETRY_SAME_GAUSS_BRACKETS','sine_layout_sha256',sh,'geometry-{:03d}.npz')
    st=json.loads((a.mean/'status.json').read_text(encoding='utf8'));req(st['layout_sha256']==lh,'mean geometry format')
    mean={z['cell']:a.mean/f'geom-{z["cell"]:03d}.npz' for z in st['cells']};req(all(digest(mean[z['cell']])==z['sha256'] for z in st['cells']),'mean data hash')
    dd=[];dhash=[]
    for j,p in enumerate(a.dev):
        s=json.loads((p/'status.json').read_text(encoding='utf8'));req(s['layout_sha256']==lh and s['bernstein_index']==j,'base difference geometry identity')
        kk={z['cell']:p/f'dev-{z["cell"]:03d}.npz' for z in s['cells']};req(all(digest(kk[z['cell']])==z['sha256'] for z in s['cells']),'difference cell identity');dd.append(kk);dhash.append(digest(p/'status.json'))
    req(set(shape)==set(geoms)==set(mean) and all(set(z)==set(shape) for z in dd),'complete exact node geometry')
    return shape,geoms,mean,dd,dhash

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True)
    d=json.loads(a.layout.read_text(encoding='utf8'));sd=json.loads(a.sine_layout.read_text(encoding='utf8'));lh=digest(a.layout);sh=digest(a.sine_layout);req(sd['layout_sha256']==lh,'sine layout identity')
    pstat=json.loads((a.design/'status.json').read_text(encoding='utf8'));req(pstat['layout_sha256']==lh and pstat['witness_sha256']==digest(a.design/'witness.npz'),'test map witness identity')
    with np.load(a.design/'witness.npz',allow_pickle=False) as w:raw=w['rawZ'];rawr=w['rawZ_re_radius'];rawi=w['rawZ_im_radius']
    s,om=F(pstat['s']),F(pstat['omega']);N,rank=raw.shape;nc=len(d['cells']);req(N==d['dimension']+nc and rank==pstat['rank'],'odd dimension')
    modes,totalrow=extended(sd);req(0<=a.start<a.stop<=433,'angular shard');modes=modes[a.start:a.stop];out=np.arange(a.start,a.stop,dtype=int);r0=modes[0]['segments'][0]['row0'];r1=modes[-1]['segments'][-1]['row1'];qnum=r1-r0;req(qnum>0,'combine high-only shard with last nonzero low rows')
    dim=N+rank;extra=np.arange(N,dim);DL=np.zeros((qnum,dim),dtype=np.complex128);GH=np.zeros((dim,dim),dtype=np.complex128)
    shape,geoms,mean,dev,devhash=all_data(a,lh,sh)
    loerr=lo_agg=hierr=hi_agg=gramerr=analytic_hi=0.;lo_node=lo_analytic=0.
    for i in range(nc):
        with np.load(shape[i],allow_pickle=False) as z,np.load(geoms[i],allow_pickle=False) as gz,np.load(mean[i],allow_pickle=False) as mg:
            ids,f,fe,ab=source(out,z,mg,[p[i] for p in dev],s,om,raw,rawr,rawi);ix=np.concatenate((ids,extra));nf=len(ix);req(f.shape[-1]==nf,'augmented source')
            weights_hi=[];le=lc=kmax=mdsum=0.
            for ell,mo in enumerate(modes):
                m=mo['m'];seg=next(s0 for s0 in mo['segments'] if s0['start']<=i<s0['stop']);weights_hi.append(seg['high_scale']);
                if seg['J']==0:continue
                A,B,ka,kb,qf=kernel0(seg,gz) if m==0 else kernel(m,seg,gz);F0=f[ell,0];F1=f[ell,1]
                p0,e0=cmul(A[0],F0);p1,e1=cmul(B[0],F1);v,e2=csum(p0,p1);mdsum=fsum(mdsum,cf(v))
                er=fsum(fsum(e0,e1),e2);er=fsum(er,fsum(fprod(frob(A[1]),cf(F0)),fprod(frob(B[1]),cf(F1))));le=fsum(le,er)
                K=frob(np.concatenate((absup(A[0],A[1]),absup(B[0],B[1])),axis=1));kmax=max(kmax,K)
                ce=fprod(qf,fsum(fprod(frob(ka),frob(ab[ell,0])),fprod(frob(kb),frob(ab[ell,1]))));lc=fsum(lc,ce)
                rs=slice(seg['row0']-r0,seg['row1']-r0);DL[rs,ix]+=v
            le=fsum(le,fprod(kmax,fe));lo_node=fsum(lo_node,le);lo_analytic=fsum(lo_analytic,lc);loerr=fsum(loerr,fsum(le,lc));lo_agg=fsum(lo_agg,mdsum)
            wh=np.asarray(weights_hi);w=pm(wh[:,None],gz['wmass_upper'][None,:]);fw=(f*w[:,None,:,None]).reshape(-1,nf)
            he=fsum(fprod(float(np.max(w)),fe),fsum(fprod(2.**-49,cf(fw)),fprod(FLOOR,4*fw.size)));hierr=fsum(hierr,he)
            gr,ge=cmul(fw.conj().T,fw);gramerr=fsum(gramerr,ge);hi_agg=fsum(hi_agg,cf(gr));GH[np.ix_(ix,ix)]+=gr
            qf,rmax,sqp=map(float,gz['analytic_scalars']);a0=frob(pm(ab,wh[:,None,None]));ae=fprod(qf,fprod(fprod(sqp,sqp),fprod(fprod(rmax,rmax),fprod(a0,a0))));analytic_hi=fsum(analytic_hi,ae)
        if i%8==7 or i==nc-1:print('odd angular',a.start,a.stop,'cell',i,'errors',loerr,hierr,'high analytic',analytic_hi,flush=True)
    lo_agg_e=fsum(fprod(4*gamma(nc+2),lo_agg),fprod(FLOOR,4*DL.size*nc));loerr=fsum(loerr,lo_agg_e)
    hi_agg_e=fsum(fprod(4*gamma(nc+2),hi_agg),fprod(FLOOR,4*GH.size*nc));gramerr=fsum(gramerr,hi_agg_e)
    GL,e=cmul(DL.conj().T,DL);gramerr=fsum(gramerr,e);g,e=csum(GL,GH);gramerr=fsum(gramerr,e)
    outp=a.out/'gram-center.npz';np.savez_compressed(outp,G=g)
    r={'classification':'VALIDATED_COMPLEX_AUGMENTED_ODD_CONTINUOUS_MIXED_GRAM_SHARD','s':str(s),'omega':str(om),'layout_sha256':lh,'sine_layout_sha256':sh,
       'design_sha256':pstat['witness_sha256'],'mean_status_sha256':digest(a.mean/'status.json'),'deviation_status_sha256':devhash,
       'angular_range':[a.start,a.stop],'rows':qnum,'full_rows':totalrow,'augmented_dimension':dim,'node_low_error':lo_node,'analytic_low_error':lo_analytic,
       'low_map_error_upper':loerr,'high_map_error_upper':hierr,'gram_roundoff_operator_upper':gramerr,'high_analytic_quadratic_error_upper':analytic_hi,
       'center_gram_sha256':digest(outp),'center_gram_frobenius_upper':cf(g),'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf8');print('PASS odd mixed',a.start,a.stop,loerr,hierr,gramerr,analytic_hi,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',type=Path,required=True);p.add_argument('--sine-layout',type=Path,required=True);p.add_argument('--old-runs',type=Path,required=True);p.add_argument('--mean',type=Path,required=True)
    p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--start',type=int,required=True);p.add_argument('--stop',type=int,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
