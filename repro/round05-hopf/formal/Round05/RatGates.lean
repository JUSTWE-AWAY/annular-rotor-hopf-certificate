module

public import Init.Data.Nat.Lemmas

@[expose] public section

namespace FSIHopF.Round05.RatGates

/-- Independent outward decimal comparisons for the strict continuous cubic
sign. The analytic error bounds and witness identities are external data. -/
theorem negativeCubicGate :
    (1754 : Nat) < 14859 ∧ 2027 < 2584 := by decide

/-- First five nonresonant original harmonic Neumann transfers at the
refined critical box, expressed with safe rational defect bounds. -/
theorem finiteHarmonicGate :
    (547 : Nat) < 1000 ∧ 248*1000 ≤ 548*(1000-547) ∧
    420 < 1000 ∧ 180*1000 ≤ 311*(1000-420) ∧
    31 < 1000 ∧ 208*1000 ≤ 215*(1000-31) ∧
    13 < 1000 ∧ 120*1000 ≤ 122*(1000-13) ∧
    21 < 1000 ∧ 136*1000 ≤ 139*(1000-21) := by decide

/-- Exact joint determinant and Neumann gates for the two uniform
high-frequency resolvents. The core/mixed/tail enclosure premises are
external mathematical certificates. -/
theorem highHarmonicGate :
    (8906787 : Nat)^2 < 4*(10999787-8628000)*(16990516-8628000) ∧
    10*117646338 ≤ 137*8628000 ∧
    15517157^2 < 4*(4999752-1190000)*(16990516-1190000) ∧
    10*113469435 ≤ 954*1190000 ∧
    137*1000 ≤ 139*(1000-14) ∧
    954*10000 ≤ 1107*(10000-1382) := by decide

theorem remainingFiniteHarmonicGate :
    (95 : Nat)*10000 ≤ 96*(10000-102) ∧
    116*10000 ≤ 119*(10000-176) ∧
    86*10000 ≤ 87*(10000-94) ∧
    106*10000 ≤ 108*(10000-162) ∧
    10*6133288014 > 8*613329*10000 ∧
    11*6133288014 > 9*613329*10000 := by decide

/-- Exact scalar inequalities for the refined local mechanism signs and
the positive physical trace functional bound. -/
theorem rotorTraceGate :
    (49 : Nat)*256*157 > 63*625*50 ∧
    0 < (98252 : Nat) ∧ 0 < (59608 : Nat) ∧
    0 < (261696 : Nat) ∧ 0 < (98442 : Nat) := by decide

/-- Newton and full energy scalar data for the improved initial stable
parameter interval `nu >= 326/25`. -/
theorem initialStabilityGate :
    5*(5296527 : Nat) + 21*1081*1081 < 50*944*1081 ∧
    2*21*1081 < 5*9440 ∧ 6*1081 < 9440 := by decide

#print axioms negativeCubicGate
#print axioms finiteHarmonicGate
#print axioms highHarmonicGate
#print axioms remainingFiniteHarmonicGate
#print axioms rotorTraceGate
#print axioms initialStabilityGate

end FSIHopF.Round05.RatGates
