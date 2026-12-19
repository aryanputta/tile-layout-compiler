/-!
# CuTe Layout Algebra — Core Definitions, Bijectivity, and Coalesce Soundness

Init-only Lean 4.15.0 formalization (zero sorry, zero custom axioms).
-/

namespace TileLayout

/-- Standard injectivity, surjectivity, and bijectivity predicates (Init-only). -/
def Injective {α β : Type} (f : α → β) : Prop :=
  ∀ x y, f x = f y → x = y

def Surjective {α β : Type} (f : α → β) : Prop :=
  ∀ y, ∃ x, f x = y

def Bijective {α β : Type} (f : α → β) : Prop :=
  Injective f ∧ Surjective f

/-- A 1D strided layout: shape `s`, stride `d`. -/
structure Layout1D where
  shape  : Nat
  stride : Nat
  deriving Repr, DecidableEq

/-- A 2D strided layout: shape `(m, n)`, stride `(s0, s1)`. -/
structure Layout2D where
  shape  : Nat × Nat
  stride : Nat × Nat
  deriving Repr, DecidableEq

/-- Evaluate a 1D layout at index `i`. -/
def eval1D (L : Layout1D) (i : Nat) : Nat :=
  i * L.stride

/-- Evaluate a 2D layout at coordinate `(r, c)`. -/
def eval2D (L : Layout2D) (r c : Nat) : Nat :=
  r * L.stride.1 + c * L.stride.2

/-- Evaluate a 2D layout at flat index `i` using row-major coordinate decomposition `(i / n, i % n)`. -/
def evalFlatRow2D (L : Layout2D) (i : Nat) : Nat :=
  eval2D L (i / L.shape.2) (i % L.shape.2)

/-- Evaluate a 2D layout at flat index `i` using CuTe col-major coordinate decomposition `(i % m, i / m)`. -/
def evalFlatCol2D (L : Layout2D) (i : Nat) : Nat :=
  eval2D L (i % L.shape.1) (i / L.shape.1)

/-- Compact row-major layout of shape `(m, n)`: stride `(n, 1)`. -/
def rowMajor (m n : Nat) : Layout2D :=
  { shape := (m, n), stride := (n, 1) }

/-- Compact column-major layout of shape `(m, n)`: stride `(1, m)`. -/
def colMajor (m n : Nat) : Layout2D :=
  { shape := (m, n), stride := (1, m) }

/-! ## Compact Row-Major Bijectivity -/

theorem rowMajor_eval_lt (m n r c : Nat) (hr : r < m) (hc : c < n) :
    eval2D (rowMajor m n) r c < m * n := by
  simp only [eval2D, rowMajor, Nat.mul_one]
  have h1 : (r + 1) * n ≤ m * n := Nat.mul_le_mul_right n hr
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

theorem rowMajor_injective (m n r₁ c₁ r₂ c₂ : Nat) (hc₁ : c₁ < n) (hc₂ : c₂ < n)
    (heq : eval2D (rowMajor m n) r₁ c₁ = eval2D (rowMajor m n) r₂ c₂) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  simp only [eval2D, rowMajor, Nat.mul_one] at heq
  have hn : 0 < n := Nat.lt_of_le_of_lt (Nat.zero_le c₁) hc₁
  have hcomm : n * r₁ + c₁ = n * r₂ + c₂ := by
    rw [Nat.mul_comm n r₁, Nat.mul_comm n r₂]; exact heq
  have hdiv : (n * r₁ + c₁) / n = (n * r₂ + c₂) / n := congrArg (· / n) hcomm
  have hmod : (n * r₁ + c₁) % n = (n * r₂ + c₂) % n := congrArg (· % n) hcomm
  rw [Nat.mul_add_div hn, Nat.div_eq_of_lt hc₁, Nat.add_zero,
      Nat.mul_add_div hn, Nat.div_eq_of_lt hc₂, Nat.add_zero] at hdiv
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hc₁,
      Nat.mul_add_mod, Nat.mod_eq_of_lt hc₂] at hmod
  exact ⟨hdiv, hmod⟩

theorem rowMajor_surjective (m n k : Nat) (hk : k < m * n) :
    ∃ r c, r < m ∧ c < n ∧ eval2D (rowMajor m n) r c = k := by
  have hn : 0 < n := by
    cases n with
    | zero => simp at hk
    | succ n' => exact Nat.succ_pos n'
  refine ⟨k / n, k % n, ?_, Nat.mod_lt k hn, ?_⟩
  · exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)
  · simp only [eval2D, rowMajor, Nat.mul_one]
    rw [Nat.mul_comm]
    exact Nat.div_add_mod k n

/-- Bundled bijection between `Fin m × Fin n` and `Fin (m * n)` for compact row-major layout. -/
def rowMajorToFin (m n : Nat) (p : Fin m × Fin n) : Fin (m * n) :=
  ⟨eval2D (rowMajor m n) p.1.val p.2.val, rowMajor_eval_lt m n p.1.val p.2.val p.1.isLt p.2.isLt⟩

theorem rowMajorToFin_bijective (m n : Nat) :
    Bijective (rowMajorToFin m n) := by
  constructor
  · intro ⟨⟨r₁, hr₁⟩, ⟨c₁, hc₁⟩⟩ ⟨⟨r₂, hr₂⟩, ⟨c₂, hc₂⟩⟩ h
    have heq : eval2D (rowMajor m n) r₁ c₁ = eval2D (rowMajor m n) r₂ c₂ := congrArg Fin.val h
    have ⟨hr, hc⟩ := rowMajor_injective m n r₁ c₁ r₂ c₂ hc₁ hc₂ heq
    subst hr; subst hc; rfl
  · intro ⟨k, hk⟩
    obtain ⟨r, c, hr, hc, hval⟩ := rowMajor_surjective m n k hk
    exact ⟨(⟨r, hr⟩, ⟨c, hc⟩), Fin.ext hval⟩

/-! ## Compact Column-Major Bijectivity -/

theorem colMajor_eval_lt (m n r c : Nat) (hr : r < m) (hc : c < n) :
    eval2D (colMajor m n) r c < m * n := by
  simp only [eval2D, colMajor, Nat.mul_one]
  have h1 : (c + 1) * m ≤ n * m := Nat.mul_le_mul_right m hc
  rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm n m] at h1
  omega

theorem colMajor_injective (m n r₁ c₁ r₂ c₂ : Nat) (hr₁ : r₁ < m) (hr₂ : r₂ < m)
    (heq : eval2D (colMajor m n) r₁ c₁ = eval2D (colMajor m n) r₂ c₂) :
    r₁ = r₂ ∧ c₁ = c₂ := by
  simp only [eval2D, colMajor, Nat.mul_one] at heq
  have hm : 0 < m := Nat.lt_of_le_of_lt (Nat.zero_le r₁) hr₁
  have hcomm : m * c₁ + r₁ = m * c₂ + r₂ := by
    rw [Nat.mul_comm m c₁, Nat.mul_comm m c₂]; omega
  have hdiv : (m * c₁ + r₁) / m = (m * c₂ + r₂) / m := congrArg (· / m) hcomm
  have hmod : (m * c₁ + r₁) % m = (m * c₂ + r₂) % m := congrArg (· % m) hcomm
  rw [Nat.mul_add_div hm, Nat.div_eq_of_lt hr₁, Nat.add_zero,
      Nat.mul_add_div hm, Nat.div_eq_of_lt hr₂, Nat.add_zero] at hdiv
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hr₁,
      Nat.mul_add_mod, Nat.mod_eq_of_lt hr₂] at hmod
  exact ⟨hmod, hdiv⟩

theorem colMajor_surjective (m n k : Nat) (hk : k < m * n) :
    ∃ r c, r < m ∧ c < n ∧ eval2D (colMajor m n) r c = k := by
  have hm : 0 < m := by
    cases m with
    | zero => simp at hk
    | succ m' => exact Nat.succ_pos m'
  refine ⟨k % m, k / m, Nat.mod_lt k hm, Nat.div_lt_of_lt_mul hk, ?_⟩
  simp only [eval2D, colMajor, Nat.mul_one]
  have h := Nat.div_add_mod k m
  rw [Nat.mul_comm] at h
  omega

/-- Bundled bijection between `Fin m × Fin n` and `Fin (m * n)` for compact column-major layout. -/
def colMajorToFin (m n : Nat) (p : Fin m × Fin n) : Fin (m * n) :=
  ⟨eval2D (colMajor m n) p.1.val p.2.val, colMajor_eval_lt m n p.1.val p.2.val p.1.isLt p.2.isLt⟩

theorem colMajorToFin_bijective (m n : Nat) :
    Bijective (colMajorToFin m n) := by
  constructor
  · intro ⟨⟨r₁, hr₁⟩, ⟨c₁, hc₁⟩⟩ ⟨⟨r₂, hr₂⟩, ⟨c₂, hc₂⟩⟩ h
    have heq : eval2D (colMajor m n) r₁ c₁ = eval2D (colMajor m n) r₂ c₂ := congrArg Fin.val h
    have ⟨hr, hc⟩ := colMajor_injective m n r₁ c₁ r₂ c₂ hr₁ hr₂ heq
    subst hr; subst hc; rfl
  · intro ⟨k, hk⟩
    obtain ⟨r, c, hr, hc, hval⟩ := colMajor_surjective m n k hk
    exact ⟨(⟨r, hr⟩, ⟨c, hc⟩), Fin.ext hval⟩

/-! ## Coalesce Semantic Preservation -/

/-- CuTe col-major coalesce soundness: when `stride.2 = shape.1 * stride.1`,
    coalescing into a 1D layout `(m * n) : stride.1` preserves flat evaluation for every `i`. -/
theorem coalesce_colMajor_sound (L : Layout2D)
    (hcontig : L.stride.2 = L.shape.1 * L.stride.1) (i : Nat) :
    eval1D { shape := L.shape.1 * L.shape.2, stride := L.stride.1 } i = evalFlatCol2D L i := by
  simp only [eval1D, evalFlatCol2D, eval2D, hcontig]
  have hdm : L.shape.1 * (i / L.shape.1) + i % L.shape.1 = i := Nat.div_add_mod i L.shape.1
  calc i * L.stride.1
      = (L.shape.1 * (i / L.shape.1) + i % L.shape.1) * L.stride.1 := by rw [hdm]
    _ = (L.shape.1 * (i / L.shape.1)) * L.stride.1 + (i % L.shape.1) * L.stride.1 := Nat.add_mul _ _ _
    _ = (i % L.shape.1) * L.stride.1 + (i / L.shape.1) * (L.shape.1 * L.stride.1) := by
          rw [Nat.add_comm, Nat.mul_comm L.shape.1 (i / L.shape.1), Nat.mul_assoc]

/-- Row-major coalesce soundness: when `stride.1 = shape.2 * stride.2`,
    coalescing into a 1D layout `(m * n) : stride.2` preserves flat row-major evaluation for every `i`. -/
theorem coalesce_rowMajor_sound (L : Layout2D)
    (hcontig : L.stride.1 = L.shape.2 * L.stride.2) (i : Nat) :
    eval1D { shape := L.shape.1 * L.shape.2, stride := L.stride.2 } i = evalFlatRow2D L i := by
  simp only [eval1D, evalFlatRow2D, eval2D, hcontig]
  have hdm : L.shape.2 * (i / L.shape.2) + i % L.shape.2 = i := Nat.div_add_mod i L.shape.2
  calc i * L.stride.2
      = (L.shape.2 * (i / L.shape.2) + i % L.shape.2) * L.stride.2 := by rw [hdm]
    _ = (L.shape.2 * (i / L.shape.2)) * L.stride.2 + (i % L.shape.2) * L.stride.2 := Nat.add_mul _ _ _
    _ = (i / L.shape.2) * (L.shape.2 * L.stride.2) + (i % L.shape.2) * L.stride.2 := by
          rw [Nat.mul_comm L.shape.2 (i / L.shape.2), Nat.mul_assoc]

/-! ## Arbitrary-Rank CuTe Mode-List Coalesce Soundness -/

/-- Evaluate a CuTe mode list `[(s₀, d₀), (s₁, d₁), ...]` in col-major order at flat index `i`. -/
def evalModes : List (Nat × Nat) → Nat → Nat
  | [], _ => 0
  | (s, d) :: rest, i => (i % s) * d + evalModes rest (i / s)

/-- Coalesce adjacent contiguous modes `(s₁, d₁) :: (s₂, d₂) :: rest` when `d₂ = s₁ * d₁`. -/
def coalesceModes : List (Nat × Nat) → List (Nat × Nat)
  | [] => []
  | [m] => [m]
  | (s₁, d₁) :: (s₂, d₂) :: rest =>
      if s₁ > 0 ∧ d₂ = s₁ * d₁ then
        coalesceModes ((s₁ * s₂, d₁) :: rest)
      else
        (s₁, d₁) :: coalesceModes ((s₂, d₂) :: rest)
termination_by modes => modes.length

private theorem evalModes_merge_step (s₁ d₁ s₂ : Nat) (rest : List (Nat × Nat)) (i : Nat) :
    evalModes ((s₁ * s₂, d₁) :: rest) i = evalModes ((s₁, d₁) :: (s₂, s₁ * d₁) :: rest) i := by
  simp only [evalModes]
  rw [Nat.div_div_eq_div_mul]
  have hmod : i % (s₁ * s₂) = i % s₁ + s₁ * ((i / s₁) % s₂) := by
    rw [Nat.mod_mul]
  rw [hmod, Nat.add_mul, Nat.mul_comm s₁ ((i / s₁) % s₂), Nat.mul_assoc, Nat.add_assoc]

/-- General arbitrary-rank CuTe coalesce soundness:
    for ANY mode list `modes` and ANY flat index `i`, `evalModes (coalesceModes modes) i = evalModes modes i`. -/
theorem coalesceModes_sound (modes : List (Nat × Nat)) :
    ∀ i, evalModes (coalesceModes modes) i = evalModes modes i := by
  match modes with
  | [] => intro i; simp [coalesceModes]
  | [_] => intro i; simp [coalesceModes]
  | (s₁, d₁) :: (s₂, d₂) :: rest =>
    intro i
    rw [coalesceModes]
    split
    · next h =>
      obtain ⟨_, hd⟩ := h
      subst hd
      rw [coalesceModes_sound ((s₁ * s₂, d₁) :: rest) i]
      exact evalModes_merge_step s₁ d₁ s₂ rest i
    · simp only [evalModes]
      rw [coalesceModes_sound ((s₂, d₂) :: rest) (i / s₁)]
      rfl
termination_by modes.length

end TileLayout
