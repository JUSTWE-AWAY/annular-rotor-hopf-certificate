"""Floating sizing only of a frequency-monotone complex phase coercivity test."""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,math,sys,time
import numpy as np
import scipy.linalg as la
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'round04-continuous-crossing'/'numerics'));sys.path.insert(0,str(ROOT/'round03-inverse'/'numerics'))
from path_rational import nu

def main(a):
    if a.out.exists():raise RuntimeError('fresh output')
    t0=time.perf_counter();s=F(9,16);vis=float(nu(s));N=5122
    if a.odd:
        with np.load(a.odd_base,allow_pickle=False) as z:G=z['G'];C=z['C'];M=z['M'];eta=z['eta']
    else:
        with np.load(a.even_base,allow_pickle=False) as z:G=z['G'];C=z['C']
        with np.load(a.odd_base,allow_pickle=False) as z:M=z['M'][:N,:N]
        eta=np.zeros(N)
    for j,p in enumerate(a.dev):
        w=float(math.comb(4,j)*s**j*(1-s)**(4-j))
        with np.load(p/'normalized.npz',allow_pickle=False) as z:C+=w*z['C']
    H=vis*G+(C+C.T)*.5+.2*np.outer(eta,eta);J=(C-C.T)/(2j);trace=np.outer(eta,eta) if a.odd else 0.;del C,G;I=np.eye(len(M));rows=[]
    # Tail sizing from independently exact envelope values (rounded here
    # only for candidate search). Accept no claim from these booleans.
    for gamma in ((.02,.035,.05,.07,.08) if a.direct else (.015,.02,.025,.03,.04)):
        for delta in ((0.,) if a.direct else (.6,.7,.8)):
            for omega in ((4.,8.,12.,20.,32.,48.,64.) if a.direct else (3.,5.,8.,12.,16.,20.,24.)):
                b=vis-.008761-gamma*.19021-(0 if a.direct else (1/delta-1)*gamma*omega*.018924)
                if b<.003:continue
                A=H+gamma*J+gamma*(1-delta)*omega*M+(gamma*(5*omega-1.25/omega))*trace
                best=None
                for a0 in (.018,.014,.01,.005,.001):
                    try:la.cholesky(A-a0*I,lower=True,check_finite=False,overwrite_a=True);best=a0;break
                    except la.LinAlgError:pass
                rows.append({'gamma':gamma,'delta':delta,'omega':omega,'tail_sizing_lower':b,'core_cholesky_target_floating':best});print(a.odd,rows[-1],flush=True)
                if best and best>=.01:break
    out={'classification':'FLOATING_PHASE_COERCIVITY_SIZING_NOT_PROOF','parity':'odd' if a.odd else 'even','cases':rows,'elapsed_seconds':time.perf_counter()-t0}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--even-base',type=Path,required=True);p.add_argument('--odd-base',type=Path,required=True);p.add_argument('--dev',type=Path,nargs=5,required=True);p.add_argument('--odd',action='store_true');p.add_argument('--direct',action='store_true');p.add_argument('--out',type=Path,required=True);main(p.parse_args())
