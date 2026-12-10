import Mathlib.Tactic

/-!
# Gullstrand–Painlevé Spatial Metric Flatness (`Metric.lean`)

Formalizes the coordinate transformation from Schwarzschild coordinates to
Gullstrand–Painlevé coordinates for `r > r_s > 0`, proving that the induced
radial spatial metric component satisfies `g_rr^{GP} = -1`.
-/

namespace FoliationVerification.Metric

/-- Schwarzschild lapse factor `f(r, r_s) = 1 - r_s / r`. -/
noncomputable def schwarzschildLapse (r r_s : ℝ) : ℝ :=
  1 - r_s / r

/-- Gullstrand–Painlevé time-coordinate radial derivative `dt_GP / dr = sqrt(r_s / r) / f`. -/
noncomputable def gpTimeDeriv (r r_s : ℝ) : ℝ :=
  Real.sqrt (r_s / r) / schwarzschildLapse r r_s

/-- Induced Gullstrand–Painlevé radial spatial metric component
`g_rr^{GP} = -1 / f + f * (dt_GP / dr)²`. -/
noncomputable def gpRadialMetric (r r_s : ℝ) : ℝ :=
  -(1 / schwarzschildLapse r r_s) + schwarzschildLapse r r_s * gpTimeDeriv r r_s ^ 2

/-- Outside the Schwarzschild horizon (`r > r_s > 0`), the Gullstrand–Painlevé
coordinate transformation flattens the spatial radial metric to `g_rr^{GP} = -1`. -/
theorem gullstrand_painleve_g_rr_eq_neg_one {r r_s : ℝ} (hrs : 0 < r_s) (hr : r_s < r) :
    gpRadialMetric r r_s = -1 := by
  have hr_pos : 0 < r := lt_trans hrs hr
  have hratio_pos : 0 < r_s / r := div_pos hrs hr_pos
  have hratio_lt : r_s / r < 1 := (div_lt_one hr_pos).mpr hr
  have hf_pos : 0 < schwarzschildLapse r r_s := by
    unfold schwarzschildLapse
    linarith
  have hf_ne : schwarzschildLapse r r_s ≠ 0 := hf_pos.ne'
  have hsq : Real.sqrt (r_s / r) ^ 2 = r_s / r := Real.sq_sqrt hratio_pos.le
  unfold gpRadialMetric gpTimeDeriv
  rw [div_pow, hsq]
  unfold schwarzschildLapse at hf_ne ⊢
  field_simp [hf_ne]
  ring

end FoliationVerification.Metric
