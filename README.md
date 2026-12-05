# Certified supercritical oscillatory bifurcation in annular flow with a torsional rotor

Zefei Yan. [Preprint DOI](https://doi.org/10.5281/zenodo.24857260).

Source and selected numerical certificate inputs for a fixed bounded annular model.

## Quick replay

From the repository root, run the saved scalar enclosure checks using Python (standard library):

    python -B repro/round04-06-delivery/replay_scalar.py --tag public-check

This checks saved bounds; it does not regenerate all interval integrations or the large external archives. The selected local spectral crossing is in Re (77.5633213, 77.5633414); the periodic branch is established locally in the specified symmetry class, not as a proof of first global instability or full orbital stability.

For the self-contained Round05 arithmetic gates, use the toolchain in `repro/round05-hopf/formal` and run `lake build` there. The Round04 Lean sources require Mathlib. The original audited Mathlib revision is 31ce06eaadf4a200c0e1407c5f10953cf606b8f8. Lean covers arithmetic bounds and selected algebraic steps, not the continuous PDE theorem end to end.

Additional numerical source routines may require NumPy, SciPy and python-flint, and do not replace the missing raw archives.

The public package omits machine-local runtimes, historical logs, large raw data and the paper source. Generated numerical receipts are supplied as verification inputs, not covered by the software license.

Project-owned software is Apache-2.0; dependencies retain their upstream licenses and are not bundled. The paper is distributed separately under CC BY 4.0.
