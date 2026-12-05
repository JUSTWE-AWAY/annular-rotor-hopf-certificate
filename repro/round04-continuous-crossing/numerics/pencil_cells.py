"""Exact interval Galerkin cell assembly with fixed frozen shape/weight input."""
from pathlib import Path
import argparse,ctypes,hashlib,json,sys,time
import numpy as np
sys.dont_write_bytecode=True

def req(c,s):
    if not c:raise RuntimeError(s)

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def directory_index(root,layout_hash):
    known={}
    for dr in [root/'smoke-01']+sorted(root.glob('shard-*')):
        st=json.loads((dr/'status.json').read_text(encoding='utf8'))
        req(st['layout_sha256']==layout_hash and st['classification']=='ARBITRARY_PRECISION_INTERVAL_NODE_AND_CAUCHY_REMAINDER_DATA','frozen input shape identity')
        for z in st['cells']:
            i=z['cell'];p=dr/f'cell-{i:03d}.npz';req(i not in known and digest(p)==z['sha256'],'shape hash')
            known[i]=p
    return known

def locate(lib):
    f=ctypes.CDLL(str(lib.resolve())).cert_pencil_cell
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags=('C_CONTIGUOUS','ALIGNED'))
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags=('C_CONTIGUOUS','ALIGNED'))
    f.argtypes=[ctypes.c_int]*4+[i]+[d]*19;f.restype=ctypes.c_int;return f

def main(a):
    start=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True)
    lh=digest(a.layout);lay=json.loads(a.layout.read_text(encoding='utf8'));ncell=len(lay['cells'])
    shape=directory_index(a.shape,lh);req(set(shape)==set(range(ncell)),'all shape cells')
    w=json.loads((a.weights/'status.json').read_text(encoding='utf8'));g=json.loads((a.geometry/'status.json').read_text(encoding='utf8'))
    req(w['layout_sha256']==g['layout_sha256']==lh and w['classification']=='REFINED_VALIDATED_GAUSS_WEIGHTS_SAME_EXACT_ROOT_BRACKETS' and g['classification']=='VALIDATED_MEAN_HATS_AND_PHYSICAL_R2_MASS_GEOMETRY','weight and mass identity')
    wi={z['cell']:z for z in w['cells']};gi={z['cell']:z for z in g['cells']}
    dev=None;di=None
    if a.dev is not None:
        dev=json.loads((a.dev/'status.json').read_text(encoding='utf8'));req(dev['layout_sha256']==lh and dev['classification']=='VALIDATED_EXACT_BERNSTEIN_BASE_DIFFERENCE_NODES_AND_ENVELOPES','deviation identity')
        di={z['cell']:z for z in dev['cells']}
    f=locate(a.library);rec=[];end=a.stop if a.stop is not None else ncell;req(0<=a.start<end<=ncell,'range')
    for i in range(a.start,end):
        wfile=a.weights/f'weights-{i:03d}.npz';gfile=a.geometry/f'geom-{i:03d}.npz';req(digest(wfile)==wi[i]['sha256'] and digest(gfile)==gi[i]['sha256'],'weight geometry hashes')
        with np.load(shape[i],allow_pickle=False) as z,np.load(wfile,allow_pickle=False) as kw,np.load(gfile,allow_pickle=False) as geo:
            ids=z['ids'];m=z['modes'];sm,sr,sa=(z[x] for x in ('shape_mid','shape_rad','shape_abs'))
            if a.odd:
                ids=np.concatenate((ids,geo['ids']));m=np.concatenate((m,np.zeros(len(geo['ids']),np.int32)))
                sm=np.concatenate((sm,geo['shape_mid']));sr=np.concatenate((sr,geo['shape_rad']));sa=np.concatenate((sa,geo['shape_abs']))
            req(np.all(ids[1:]>ids[:-1]) and sm.shape==(len(ids),7,64),'unique active basis')
            if a.dev is None:b,br,ba=(z[x] for x in ('base_mid','base_rad','base_abs'))
            else:
                p=a.dev/f'dev-{i:03d}.npz';req(digest(p)==di[i]['sha256'],'base difference hash')
                with np.load(p,allow_pickle=False) as inp:b,br,ba=(inp[x] for x in ('base_mid','base_rad','base_abs'))
            n=len(ids);mb=len(b);req(b.shape==(mb,4,64),'base shape')
            qcoef=np.concatenate((z['qcoef'],geo['qcoef']));args=[sm,sr,sa,b,br,ba,kw['eweight_mid'],kw['eweight_rad'],kw['cweight_mid'],kw['cweight_rad'],geo['mweight_mid'],geo['mweight_rad'],qcoef]
            gg,gr,cc,cr,mm,mr=[np.zeros((n,n),dtype=np.float64) for _ in range(6)]
            ec=f(n,mb,64,int(a.odd),m,*args,gg,gr,cc,cr,mm,mr);req(ec==0,f'compiled kernel input/finite code {ec}')
            req(np.all(abs(gg-gg.T)<=gr+gr.T) and np.all(abs(mm-mm.T)<=mr+mr.T),'symmetry check')
            dest=a.out/f'forms-{i:03d}.npz';np.savez_compressed(dest,ids=ids,modes=m,G=gg,Gr=gr,C=cc,Cr=cr,M=mm,Mr=mr)
        rec.append({'cell':i,'sha256':digest(dest),'shape_sha256':digest(shape[i]),'mass_geometry_sha256':digest(gfile),'active_columns':n,'max_convection_radius':float(np.max(cr))});print('pencil cell',i,n,rec[-1]['max_convection_radius'],flush=True)
    out=dict(classification='VALIDATED_EXACT_PHYSICAL_MASS_AND_PARITY_CELL_FORMS',layout_sha256=lh,parity='odd' if a.odd else 'even',
             deviation_sha256=None if dev is None else digest(a.dev/'status.json'),deviation_index=None if dev is None else dev['bernstein_index'],
             mass_geometry_sha256=digest(a.geometry/'status.json'),weights_sha256=digest(a.weights/'status.json'),library_sha256=digest(a.library),cells=rec,range=[a.start,end],elapsed_seconds=time.perf_counter()-start)
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS',out['parity'],len(rec),out['elapsed_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--layout',type=Path,required=True);p.add_argument('--shape',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--library',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--odd',action='store_true');p.add_argument('--dev',type=Path);p.add_argument('--start',type=int,default=0);p.add_argument('--stop',type=int);main(p.parse_args())
