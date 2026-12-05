module

public import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

@[expose] public section

namespace FSIHopF.Round04

noncomputable section

def d : ℝ := 903125555063/10^18
def energy : ℝ := 81/10
def inverseCeiling : ℝ := 180
def nonlin : ℝ := 21/5
def viscosityRadius : ℝ := 1/10^7
def ballRadius : ℝ := 1/2000

/-- Exact scalar gate for the frozen-base parameter contraction. The
continuous field/norm/inverse inputs are independently certified data. -/
theorem accepted_parameter_gate :
    inverseCeiling*(d+viscosityRadius*(energy+ballRadius)+nonlin*ballRadius^2) =
      24868579995567/50000000000000000 ∧
    inverseCeiling*(d+viscosityRadius*(energy+ballRadius)+nonlin*ballRadius^2) < ballRadius ∧
    inverseCeiling*(viscosityRadius+2*nonlin*ballRadius) = 378009/500000 ∧
    inverseCeiling*(viscosityRadius+2*nonlin*ballRadius) < 1 := by
  norm_num [d, energy, inverseCeiling, nonlin, viscosityRadius, ballRadius]

/-- Exact viscosity-to-Reynolds interval endpoints. -/
theorem reynolds_interval_endpoints :
    2/((2:ℝ)/77+viscosityRadius) = 1540000000/20000077 ∧
    2/((2:ℝ)/77-viscosityRadius) = 1540000000/19999923 ∧
    0 < (2:ℝ)/77-viscosityRadius := by
  norm_num [viscosityRadius]

#print axioms accepted_parameter_gate
#print axioms reynolds_interval_endpoints

end

end FSIHopF.Round04
