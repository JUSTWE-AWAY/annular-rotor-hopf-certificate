"""Portable replay of the final scalar/analytic gates on saved continuous receipts."""
from pathlib import Path
import argparse, os, subprocess, sys, json, hashlib

ROOT=Path(__file__).resolve().parent.parent
DEL=Path(__file__).resolve().parent

def main(a):
    out=(DEL/'replays'/a.tag).resolve();assert out.parent==(DEL/'replays').resolve() and not out.exists();out.mkdir(parents=True);e=ROOT/'round04-continuous-crossing'/'evidence';f=ROOT/'round05-hopf'/'evidence';g=ROOT/'round06-deepening'/'evidence';r4=e.parent/'numerics';r5=f.parent/'numerics';r6=g.parent/'numerics';env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TMP=str(out),TEMP=str(out),TMPDIR=str(out));log=[]
    def run(script,*args):
        cmd=[sys.executable,'-B',str(script)]+[str(x) for x in args];p=subprocess.run(cmd,text=True,capture_output=True,env=env,cwd=ROOT);print(p.stdout,end='');print(p.stderr,end='',file=sys.stderr);log.append({'command':cmd,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr});(out/'replay-log.json').write_text(json.dumps(log,indent=2)+'\n',encoding='utf8');assert p.returncode==0,script
    critical=out/'critical.json';common=['--witness',e/'global-eigen-refined-03'/'witness.json','--pair',e/'global-pair-refined-03.json','--sens',e/'global-sensitivity-refined-03.json','--primal',e/'global-res-refined-primal-03.json','--adjoint',e/'global-res-refined-adjoint-03.json','--actions',e/'global-actions-refined-03.json','--par-primal',e/'parameter-action-refined-primal-03.json','--par-adjoint',e/'parameter-action-refined-adjoint-03.json','--base',e/'ultra-branch-wide-02.json','--base-old',e/'refined-branch-wide-01.json','--distance',e/'ultra-path-distance-01.json','--curvature',e/'path-curvature-ultra-01.json','--mass',e/'mass-constants-01.json','--inv',e/'odd-inverse-01.json','--region',e/'odd-region-01.json','--mixed',e/'mixed-deviation-01.json','--cores',*[e/f'odd-core-{i}-status-01.json' for i in range(5)],'--deriv',*[e/f'deriv-env-{i}-01.json' for i in range(4)],'--base-relative','new','--q-envelope',f/'weak-product-primal-01.json','--p-envelope',f/'refined-action-envelope-adjoint-01.json']
    run(r4/'verify_weak_product.py' if (r4/'verify_weak_product.py').exists() else r5/'verify_weak_product.py','--primal',f/'refined-action-envelope-primal-01.json','--out',out/'weak-product.json')
    run(r4/'verify_critical_box.py',*common,'--h-scale',100000,'--h-count',100,'--out',critical)
    run(r4/'verify_critical_uniqueness.py','--critical',critical,'--out',out/'unique.json')
    run(r4/'verify_refined_audit.py','--old',e/'critical-box-02.json','--new',critical,'--uniqueness',out/'unique.json','--out',out/'critical-audit.json')
    common2=['--critical',critical,'--base',e/'ultra-branch-wide-02.json','--base-old',e/'refined-branch-wide-01.json','--distance',e/'ultra-path-distance-01.json']
    anchors=[f/'h1-inverse-02'/'status.json',f/'h2-inverse-01'/'status.json']+[f/f'h{i}thin-inverse-01.json' for i in range(3,14)]
    finite=out/'finite.json';run(r5/'verify_harmonic_transfer.py',*common2,'--mass',e/'mass-constants-01.json','--index',*range(1,14),'--anchor',*anchors,'--out',finite)
    # The original accepted cubic source used just harmonics 1..5; the
    # transfer below is separately replayed to reproduce that exact binding.
    cubicinv=out/'cubic-inverse.json';run(r5/'verify_harmonic_transfer.py',*common2,'--mass',e/'mass-constants-01.json','--index',*range(1,6),'--anchor',*anchors[:5],'--out',cubicinv)
    high=out/'high.json';run(r5/'verify_high_transfer.py',*common2,'--high',f/'h8scaling-inverse-01.json',f/'h9scaling-inverse-01.json','--out',high)
    run(r5/'verify_high_transfer.py',*common2,'--high',f/'h12scaling-inverse-01.json',f/'h13scaling-inverse-01.json','--out',out/'high-second.json')
    cubic=out/'cubic.json';act=[f/'action-h11-p-refined-02.json',f/'action-h11-q-refined-02.json']+[f/f'hopf-action-{x}-fast-03.json' for x in ('h20-p','h20-qbar','qbar-z11','q-z11','q-z20')];res=[f/f'{x}-residual-fast-03.json' for x in ('h11','h20','z11','z20')];run(r5/'verify_cubic_sign.py','--witness',e/'global-eigen-refined-03'/'witness.json','--correction',f/'l1-refined-M208N104-01'/'status.json','--critical',critical,'--base',e/'ultra-branch-wide-02.json','--distance',e/'ultra-path-distance-01.json','--mass',e/'mass-constants-01.json','--inverse',cubicinv,'--q-bound',f/'weak-product-primal-01.json','--p-bound',f/'refined-action-envelope-adjoint-01.json','--scalar',f/'cubic-exact-fast-03.json','--pair',e/'global-pair-refined-03.json','--action',*act,'--residual',*res,'--out',cubic)
    hopf=out/'hopf.json';run(r5/'verify_hopf_completion.py','--critical',critical,'--cubic',cubic,'--finite',finite,'--high',high,'--out',hopf);run(r5/'verify_hopf_amplitude.py','--critical',critical,'--cubic',cubic,'--hopf',hopf,'--out',out/'amplitude.json')
    run(r6/'verify_rotor_sensitivity.py','--witness',e/'global-eigen-refined-03'/'witness.json','--critical',critical,'--pair',e/'global-pair-refined-03.json','--out',out/'rotor.json');run(r6/'verify_initial_stability.py','--out',out/'initial.json')
    if not a.skip_tube:run(r6/'verify_selected_branch_tube.py',*common,'--out',out/'tube.json')
    # Classification and result-level agreement is independent of elapsed
    # times, logs or absolute replay directories.
    checks=[(critical,e/'critical-box-refined-03.json','Re_interval'),(cubic,f/'cubic-sign-continuous-01.json','coefficient_interval'),(hopf,f/'hopf-completion-01.json','ell1_open'),(out/'rotor.json',g/'rotor-sensitivity-01.json','critical_Re_c'),(out/'initial.json',g/'initial-stability-refined-02.json','Re_upper')]
    for x,y,k in checks:assert json.loads(x.read_text(encoding='utf8'))[k]==json.loads(y.read_text(encoding='utf8'))[k],k
    (out/'status.json').write_text(json.dumps({'classification':'FINAL_SCALAR_REPLAY_PASS','steps':len(log),'relative_results_exactly_match':[k for x,y,k in checks]},indent=2)+'\n',encoding='utf8');print('FINAL SCALAR REPLAY PASS')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--skip-tube',action='store_true');main(p.parse_args())
