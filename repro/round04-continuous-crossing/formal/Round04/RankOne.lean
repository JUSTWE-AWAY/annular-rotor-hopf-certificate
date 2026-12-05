module

public import Mathlib.Algebra.Module.Equiv.Basic
public import Mathlib.Basic.Complex.Basic

@[expose] public section

namespace FSIHopF.Round04

/-- A rank-one removal from an invertible map reduces its nonzero kernel
condition to a single exact scalar. This algebra is not a proof of the
PDE shifted inverse or of the scalar's zeros. -/
theorem rank_one_kernel_iff {E : Type*} [AddCommGroup E] [Module ℂ E]
    (S : E ≃ₗ[ℂ] E) (b : E) (ell : E →ₗ[ℂ] ℂ) :
    (∃ x : E, x ≠ 0 ∧ S x - (ell x) • b = 0) ↔
      ell (S.symm b) = 1 := by
  constructor
  · rintro ⟨x, hx, he⟩
    have hS : S x = (ell x) • b := sub_eq_zero.mp he
    have hX : x = (ell x) • S.symm b := by
      apply S.injective
      simpa using hS
    have h0 : ell x ≠ 0 := by
      intro h
      apply hx
      rw [hX, h, zero_smul]
    have hh : ell x = ell x * ell (S.symm b) := by
      calc
        ell x = ell ((ell x) • S.symm b) := congrArg ell hX
        _ = ell x * ell (S.symm b) := by simp [smul_eq_mul]
    apply (mul_left_cancel₀ h0)
    simpa using hh.symm
  · intro h
    refine ⟨S.symm b, ?_, ?_⟩
    · intro hz
      rw [hz, map_zero] at h
      exact zero_ne_one h
    · simp [h]

#print axioms rank_one_kernel_iff

end FSIHopF.Round04
