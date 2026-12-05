module

public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

@[expose] public section

namespace FSIHopF.Round04

/-- Pointwise real form positivity transfers from the three quadratic
Bernstein coefficients to the full parameter interval. Applying this to
quadratic matrix forms is the mathematical high-frequency core argument. -/
theorem quadratic_bernstein_lower (a b c δ t : ℝ)
    (ha : δ ≤ a) (hb : δ ≤ b) (hc : δ ≤ c)
    (ht : 0 ≤ t) (ht1 : t ≤ 1) :
    δ ≤ (1-t)^2*a + 2*t*(1-t)*b + t^2*c := by
  have h0 : 0 ≤ (1-t)^2 := sq_nonneg _
  have h1 : 0 ≤ 2*t*(1-t) :=
    mul_nonneg (mul_nonneg (by norm_num) ht) (sub_nonneg.mpr ht1)
  have h2 : 0 ≤ t^2 := sq_nonneg _
  have hs : (1-t)^2 + 2*t*(1-t) + t^2 = 1 := by ring
  calc
    δ = ((1-t)^2 + 2*t*(1-t) + t^2)*δ := by rw [hs, one_mul]
    _ = (1-t)^2*δ + 2*t*(1-t)*δ + t^2*δ := by ring
    _ ≤ _ := add_le_add (add_le_add (mul_le_mul_of_nonneg_left ha h0)
      (mul_le_mul_of_nonneg_left hb h1)) (mul_le_mul_of_nonneg_left hc h2)

#print axioms quadratic_bernstein_lower

end FSIHopF.Round04
