module

public import Init.Data.Nat.Lemmas

@[expose] public section

namespace FSIHopF.Round04.RatGates

abbrev den : Nat := 50000000
abbrev a : Nat := 959244
abbrev b : Nat := 846023
abbrev g : Nat := 1108274
abbrev c : Nat := 345500

/-- Denominator-cleared rational determinant and inverse scalar gate only. -/
theorem evenWideGate :
    0 < c ∧ c ≤ a ∧ c ≤ b ∧
    g*g < 4*(a-c)*(b-c) ∧ 2251*den ≤ 326*c*1000 := by decide

abbrev denN : Nat := 1000000000000000000
abbrev d : Nat := 518571060903
abbrev radius : Nat := 338108331708756

theorem evenWideNewton :
    radius = 2*326*d ∧
    326*(5*d*denN+21*radius*radius) < 5*radius*denN ∧
    2*326*21*radius < 5*denN := by decide

abbrev od : Nat := 1000000000000
abbrev oa : Nat := 17042649333
abbrev ob : Nat := 16912895346
abbrev og : Nat := 21896260278
abbrev oc : Nat := 6020000000
abbrev eold : Nat := 11463752381971

/-- Common continuous stabilized spectral box algebra. The operator
and its interval matrix/tail premises are external mathematical data. -/
theorem oddBoxGate :
    0 < oc ∧ oc ≤ oa ∧ oc ≤ ob ∧
    og*og < 4*(oa-oc)*(ob-oc) ∧
    27788559*od ≤ 462*oc*10000000 ∧ 12*462*eold < denN ∧
    462*denN ≤ 494*(denN-12*462*eold) := by decide

#print axioms evenWideGate
#print axioms evenWideNewton
#print axioms oddBoxGate

/-- Strict outward scalar inequalities at the continuous critical box.
The external audit binds these outward rational integers to the saved
degree/derivative certificate. All denominators here are cleared. -/
theorem criticalScalarGate :
    (2131 : Nat) < 3408 ∧
    131000 < 2290000 ∧
    740*100000000 + 200000*131000 < 47000*(2290000-131000) ∧
    1016*3003 > 3042*1000 := by decide

#print axioms criticalScalarGate

/-- Uniform Jacobian-error contraction, using outward constants from the
critical scalar estimate. This checks only the cleared scalar comparisons. -/
theorem criticalUniqueGate :
    (100 : Nat)*(740*100000000 + 130000*131000) < 27*148600*2290000 ∧
    100*131000 < 6*2290000 ∧ 27+6 < 100 := by decide

/-- Neumann transfer for the unmodified even pencil at the first and
second critical harmonics. The PDE perturbation premises are external. -/
theorem evenNonresonantGate :
    (671 : Nat) < 1000 ∧ 248*1000 ≤ 754*(1000-671) ∧
    512 < 1000 ∧ 180*1000 ≤ 369*(1000-512) := by decide

#print axioms criticalUniqueGate
#print axioms evenNonresonantGate

/-- Exact refined outward scalar degree, Jacobian and slope bounds. -/
theorem refinedCriticalGate :
    (3074 : Nat) < 3408 ∧ 6 < 1000 ∧ 1479 > 1000 := by decide

#print axioms refinedCriticalGate

end FSIHopF.Round04.RatGates
