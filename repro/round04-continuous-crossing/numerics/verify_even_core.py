"""Certify the same frozen low-rank test map for each Bernstein coefficient."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from rounding import *
from finite_schur import digest,rational_ball
from path_rational import nu

def main(a):
    t0=time.perf_counter();req(not a.out.exists(),'fresh output');a.out.mkdir(parents=True)
    z0=json.loads(a.old_status.read_text(encoding='utf8'));zd=json.loads((a.dev/'status.json').read_text(encoding='utf8'));zp=json.loads(a.pre_status.read_text(encoding='utf8'))
    req(z0['normalized_forms_sha256']==digest(a.old) and zd['normalized_sha256']==digest(a.dev/'normalized.npz') and zp['raw_response_sha256']==digest(a.pre),'source identities')
    req(z0['layout_sha256']==zd['layout_sha256']==zp['layout_sha256'] and zd['parity']=='even','fixed same energy coordinates')
    j=zd['deviation_index'];v=nu(F(j,4));eps=z0['energy_gram_defect_upper']
    with np.load(a.pre,allow_pickle=False) as p:U=p['U'];Z=p['Z']
    with np.load(a.old,allow_pickle=False) as p,np.load(a.dev/'normalized.npz',allow_pickle=False) as q:
        J=plus(plus((p['C'],p['Cr']),(q['C'],q['Cr'])),times((p['G'],p['Gr']),rational_ball(v)))
    Q=mm(exact(Z.T),J);mat=plus(J,mm(exact(U),Q));H=times(plus(mat,tr(mat)),exact(.5));del Q,mat,J
    lower=None;tries=[]
    for target in [.0195,.019,.0185,.018,.017,.016,.015,.012,.01,.008,.005,.001]:
        try:
            l,e=psd_lower(H,target);tries.append([target,l,e]);lower=(l,e,target);break
        except la.LinAlgError:tries.append([target,'no Cholesky witness'])
    req(lower is not None,'positive lower core')
    l,e,target=lower;outward=math.nextafter(l/float(pa(1.,eps)),-math.inf);req(outward>0,'strict positive core')
    # A rational floor of the binary64 outward lower, independently checked.
    low=F(math.floor(outward*10**9),10**9);req(F.from_float(outward)>=low,'rational core floor')
    out={'classification':'VERIFIED_FINITE_SAME_TEST_MAP_AT_BERNSTEIN_PARAMETER_COEFFICIENT','j':j,'nu':str(v),'deviation_status_sha256':digest(a.dev/'status.json'),
         'old_sha256':digest(a.old),'pre_response_sha256':digest(a.pre),'tries':tries,'euclidean_core_lower':l,'energy_core_lower':str(low),'energy_core_lower_display':float(low),'elapsed_seconds':time.perf_counter()-t0}
    (a.out/'status.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print('PASS',j,low,'trial',target,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--old-status',type=Path,required=True);p.add_argument('--pre',type=Path,required=True);p.add_argument('--pre-status',type=Path,required=True)
    p.add_argument('--dev',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
