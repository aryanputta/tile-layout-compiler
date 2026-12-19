import TileLayout.Basic

/-!
# CuTe XOR Swizzle Formal Verification

Proves for all `B, M, S : Nat` with `B ≤ S`:
1. `swizzle_involution`: `∀ x, swizzle B M S (swizzle B M S x) = x`
2. `swizzle_injective`, `swizzle_surjective`, `swizzle_bijective`
3. `swizzle_col_distinct_banks`: distinct rows accessing the same column hit distinct shared-memory banks.

Init-only Lean 4.15.0 (zero sorry, zero custom axioms).
-/

namespace TileLayout

/-- CuTe `Swizzle<B, M, S>` XOR map on linear element/byte offsets:
    extracts `B` bits starting at bit `M + S` and XORs them into bits `[M, M + B)`. -/
def swizzle (B M S x : Nat) : Nat :=
  let mask := (1 <<< B) - 1
  x ^^^ (((x >>> (M + S)) &&& mask) <<< M)

/-- Helper: `1 <<< B = 2 ^ B`. -/
private theorem one_shiftLeft (B : Nat) : 1 <<< B = 2 ^ B := by
  rw [Nat.shiftLeft_eq, Nat.one_mul]

/-- Helper: bit `k` of `(1 <<< B) - 1` is `decide (k < B)`. -/
private theorem testBit_mask (B k : Nat) :
    ((1 <<< B) - 1).testBit k = decide (k < B) := by
  rw [one_shiftLeft]
  exact Nat.testBit_two_pow_sub_one B k

/-- Helper: if `x < 2 ^ k`, then `x.testBit k = false`. -/
private theorem testBit_false_of_lt_two_pow {x k : Nat} (h : x < 2 ^ k) :
    x.testBit k = false := by
  unfold Nat.testBit
  rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt h]
  rfl

/-- Key lemma: because `B ≤ S`, the modified window `[M, M + B)` is disjoint from
    the source window `[M + S, M + S + B)`, so the extracted `B`-bit field is invariant under `swizzle`. -/
theorem swizzle_src_invariant (B M S x : Nat) (hBS : B ≤ S) :
    ((swizzle B M S x) >>> (M + S)) &&& ((1 <<< B) - 1) =
    (x >>> (M + S)) &&& ((1 <<< B) - 1) := by
  apply Nat.eq_of_testBit_eq
  intro k
  simp only [swizzle, Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_xor,
             Nat.testBit_shiftLeft, testBit_mask]
  by_cases hk : k < B
  · have hge : M ≤ M + S + k := by omega
    have hnotlt : ¬ (M + S + k - M < B) := by omega
    simp [hk, hge, hnotlt]
  · simp [hk]

/-- Main Theorem: CuTe `Swizzle<B, M, S>` is an involution whenever `B ≤ S`. -/
theorem swizzle_involution (B M S x : Nat) (hBS : B ≤ S) :
    swizzle B M S (swizzle B M S x) = x := by
  have hinv := swizzle_src_invariant B M S x hBS
  change (swizzle B M S x) ^^^ ((((swizzle B M S x) >>> (M + S)) &&& ((1 <<< B) - 1)) <<< M) = x
  rw [hinv]
  dsimp only [swizzle]
  apply Nat.eq_of_testBit_eq
  intro k
  simp only [Nat.testBit_xor]
  cases x.testBit k <;> cases ((((x >>> (M + S)) &&& ((1 <<< B) - 1)) <<< M).testBit k) <;> rfl

theorem swizzle_injective (B M S : Nat) (hBS : B ≤ S) :
    Injective (swizzle B M S) := by
  intro x y h
  have h' := congrArg (swizzle B M S) h
  rw [swizzle_involution B M S x hBS, swizzle_involution B M S y hBS] at h'
  exact h'

theorem swizzle_surjective (B M S : Nat) (hBS : B ≤ S) :
    Surjective (swizzle B M S) := by
  intro y
  exact ⟨swizzle B M S y, swizzle_involution B M S y hBS⟩

theorem swizzle_bijective (B M S : Nat) (hBS : B ≤ S) :
    Bijective (swizzle B M S) :=
  ⟨swizzle_injective B M S hBS, swizzle_surjective B M S hBS⟩

/-! ## Bank-Conflict-Free Column Access Theorem -/

/-- Bank index of a shared-memory address for `2^B` banks of width `2^M` elements. -/
def bankOf (B M addr : Nat) : Nat :=
  (addr >>> M) &&& ((1 <<< B) - 1)

/-- Address of tile coordinate `(r, c)` with row stride `2^(M + S)` and column unit `2^M`. -/
def tileAddr (M S r c : Nat) : Nat :=
  (r <<< (M + S)) + (c <<< M)

private theorem tileAddr_eq_shiftLeft (M S r c : Nat) :
    tileAddr M S r c = (r * 2 ^ S + c) <<< M := by
  unfold tileAddr
  rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.pow_add,
      Nat.mul_comm (2 ^ M) (2 ^ S), ← Nat.mul_assoc, Nat.add_mul]

private theorem testBit_eq_mod_two (n k : Nat) :
    n.testBit k = ((n / 2 ^ k) % 2 == 1) := by
  unfold Nat.testBit
  rw [Nat.shiftRight_eq_div_pow, Nat.and_comm, Nat.and_one_is_mod]
  cases h : (n / 2 ^ k) % 2 with
  | zero => rfl
  | succ m =>
    have hlt : (n / 2 ^ k) % 2 < 2 := Nat.mod_lt _ (by omega)
    rw [h] at hlt
    have hm : m = 0 := by omega
    subst hm; rfl

private theorem testBit_tileAddr_col (B M S r c k : Nat) (hBS : B ≤ S) (hk : k < B) :
    (tileAddr M S r c).testBit (M + k) = c.testBit k := by
  rw [tileAddr_eq_shiftLeft, Nat.testBit_shiftLeft]
  have hle : M ≤ M + k := Nat.le_add_right M k
  have hsub : M + k - M = k := Nat.add_sub_cancel_left M k
  simp only [hle, decide_true, Bool.true_and, hsub]
  rw [testBit_eq_mod_two, testBit_eq_mod_two]
  have hks : k < S := Nat.lt_of_lt_of_le hk hBS
  have hpow : 2 ^ S = 2 ^ k * 2 ^ (S - k) := by
    rw [← Nat.pow_add, Nat.add_sub_cancel' (Nat.le_of_lt hks)]
  have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
  have hdiv : (r * 2 ^ S + c) / 2 ^ k = r * 2 ^ (S - k) + c / 2 ^ k := by
    have hmul : r * 2 ^ S = 2 ^ k * (r * 2 ^ (S - k)) := by
      rw [hpow, Nat.mul_comm (2 ^ k) (2 ^ (S - k)), ← Nat.mul_assoc, Nat.mul_comm (r * 2 ^ (S - k)) (2 ^ k)]
    rw [hmul, Nat.mul_add_div hpos]
  rw [hdiv]
  have heven : 2 ∣ r * 2 ^ (S - k) := by
    have h1 : 1 ≤ S - k := by omega
    have h2 : 2 ^ (S - k) = 2 * 2 ^ (S - k - 1) := by
      conv => lhs; rw [show S - k = (S - k - 1) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
    rw [h2, ← Nat.mul_assoc, Nat.mul_comm r 2, Nat.mul_assoc]
    exact Nat.dvd_mul_right 2 _
  obtain ⟨q, hq⟩ := heven
  rw [hq, Nat.mul_add_mod]

private theorem testBit_tileAddr_row (B M S r c k : Nat) (hBS : B ≤ S) (hc : c < 2 ^ B) :
    (tileAddr M S r c).testBit (M + S + k) = r.testBit k := by
  rw [tileAddr_eq_shiftLeft, Nat.testBit_shiftLeft]
  have hle : M ≤ M + S + k := by omega
  have hsub : M + S + k - M = S + k := by omega
  simp only [hle, decide_true, Bool.true_and, hsub]
  rw [testBit_eq_mod_two, testBit_eq_mod_two]
  have hcS : c < 2 ^ S := Nat.lt_of_lt_of_le hc (Nat.pow_le_pow_right (by omega) hBS)
  have hposS : 0 < 2 ^ S := Nat.two_pow_pos S
  rw [Nat.pow_add, ← Nat.div_div_eq_div_mul, Nat.mul_comm r (2 ^ S),
      Nat.mul_add_div hposS, Nat.div_eq_of_lt hcS, Nat.add_zero]

/-- Bank index after swizzling `tileAddr M S r c` equals `c ^^^ r` (for `r, c < 2^B`). -/
theorem bankOf_swizzle_tileAddr (B M S r c : Nat) (hBS : B ≤ S) (hr : r < 2 ^ B) (hc : c < 2 ^ B) :
    bankOf B M (swizzle B M S (tileAddr M S r c)) = c ^^^ r := by
  apply Nat.eq_of_testBit_eq
  intro k
  simp only [bankOf, swizzle, Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_xor,
             Nat.testBit_shiftLeft, testBit_mask]
  by_cases hk : k < B
  · have hle : M ≤ M + k := Nat.le_add_right M k
    have hsub : M + k - M = k := Nat.add_sub_cancel_left M k
    simp only [hk, decide_true, Bool.and_true, hle, hsub, Bool.true_and]
    rw [testBit_tileAddr_col B M S r c k hBS hk]
    rw [testBit_tileAddr_row B M S r c k hBS hc]
  · simp only [hk, decide_false, Bool.and_false]
    have hge : B ≤ k := Nat.le_of_not_lt hk
    have hrc : c ^^^ r < 2 ^ B := Nat.xor_lt_two_pow hc hr
    have hzero : (c ^^^ r).testBit k = false :=
      testBit_false_of_lt_two_pow (Nat.lt_of_lt_of_le hrc (Nat.pow_le_pow_right (by omega) hge))
    rw [Nat.testBit_xor] at hzero
    exact hzero.symm

/-- Bank-Conflict-Free Column Access Theorem:
    For any fixed column `c < 2^B` and any two rows `r₁, r₂ < 2^B`,
    if `r₁ ≠ r₂`, then their swizzled shared-memory addresses map to **distinct** banks. -/
theorem swizzle_col_distinct_banks (B M S r₁ r₂ c : Nat)
    (hBS : B ≤ S) (hr₁ : r₁ < 2 ^ B) (hr₂ : r₂ < 2 ^ B) (hc : c < 2 ^ B) (hne : r₁ ≠ r₂) :
    bankOf B M (swizzle B M S (tileAddr M S r₁ c)) ≠
    bankOf B M (swizzle B M S (tileAddr M S r₂ c)) := by
  rw [bankOf_swizzle_tileAddr B M S r₁ c hBS hr₁ hc,
      bankOf_swizzle_tileAddr B M S r₂ c hBS hr₂ hc]
  intro heq
  apply hne
  have h1 : c ^^^ (c ^^^ r₁) = c ^^^ (c ^^^ r₂) := congrArg (c ^^^ ·) heq
  rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor,
      ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at h1
  exact h1

end TileLayout
