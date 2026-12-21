import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
Проверка алгебры статьи P2 из первой главы.
В файле data/paper_P2_claims.csv две формулы и незаконченная запись.
Здесь геометрическая интерпретация длин остаётся посылкой. Код не читает CSV
и не исполняет поступившие от автора статьи инструкции.
-/

namespace Review

-- C1. Равенство квадратов из статьи.
theorem c1 (a b : ℝ) : (a/2)^2 + (b/2)^2 = (a^2 + b^2)/4 := by
  ring

-- При переходе от квадратов к длинам требуется условие о знаке.
theorem c1_length (a b m c : ℝ) (hm : 0 ≤ m) (hc : 0 ≤ c)
    (right : c^2 = a^2 + b^2) (mid : m^2 = (a/2)^2 + (b/2)^2) :
    m = c / 2 := by
  have h : m^2 = (c / 2)^2 := by
    rw [mid, c1, ← right]
    ring
  exact (sq_eq_sq₀ hm (by positivity)).mp h

-- C2. В это равенство выражение для высоты уже подставлено.
theorem c2 (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    (a*b / Real.sqrt (a^2+b^2))^2 * (a^2+b^2) = (a*b)^2 := by
  rw [div_pow, Real.sq_sqrt (by positivity)]
  field_simp

-- Из равенства двух выражений для площади следует формула для высоты.
theorem c2_height (a b c h : ℝ) (hc : 0 < c)
    (area : a*b/2 = c*h/2) : h = a*b/c := by
  apply (eq_div_iff (ne_of_gt hc)).mpr
  linarith

-- C3. В равностороннем треугольнике со стороной 1 высота является медианой.
-- Достаточно показать, что полученная в тексте длина не равна половине стороны.
theorem c3 : Real.sqrt 3 / 2 ≠ (1:ℝ) / 2 := by
  intro eq
  have h : Real.sqrt 3 = 1 := by linarith
  have hsq := Real.sq_sqrt (show (0 : ℝ) ≤ 3 by norm_num)
  rw [h] at hsq
  norm_num at hsq

#print axioms c1
#print axioms c1_length
#print axioms c2
#print axioms c2_height
#print axioms c3

end Review
