import TileLayout.Basic

/-!
# CuTe `logical_divide` Tiling Soundness

Proves that 1D and 2D tiling (`logical_divide`) form exact bijections between
`(tile_idx, in_tile_idx)` coordinates and flat indices, preserving layout evaluation.

Init-only Lean 4.15.0 (zero sorry, zero custom axioms).
-/

namespace TileLayout

/-! ## 1D Logical Divide -/

/-- Map `(tileIdx, inTileIdx)` to a flat index for tile size `t`. -/
def tiledToFlat1D (t tileIdx inTileIdx : Nat) : Nat :=
  tileIdx * t + inTileIdx

/-- Inverse map: flat index `i` to `(tileIdx, inTileIdx)` for tile size `t`. -/
def flatToTiled1D (t i : Nat) : Nat × Nat :=
  (i / t, i % t)

theorem logicalDivide1D_left_inv (t tileIdx inTileIdx : Nat) (hin : inTileIdx < t) :
    flatToTiled1D t (tiledToFlat1D t tileIdx inTileIdx) = (tileIdx, inTileIdx) := by
  have ht : 0 < t := Nat.lt_of_le_of_lt (Nat.zero_le inTileIdx) hin
  simp only [flatToTiled1D, tiledToFlat1D, Prod.mk.injEq]
  rw [Nat.mul_comm tileIdx t]
  constructor
  · rw [Nat.mul_add_div ht, Nat.div_eq_of_lt hin, Nat.add_zero]
  · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hin]

theorem logicalDivide1D_right_inv (t i : Nat) :
    tiledToFlat1D t (flatToTiled1D t i).1 (flatToTiled1D t i).2 = i := by
  simp only [tiledToFlat1D, flatToTiled1D]
  rw [Nat.mul_comm]
  exact Nat.div_add_mod i t

theorem tiledToFlat1D_lt (numTiles t tileIdx inTileIdx : Nat)
    (htile : tileIdx < numTiles) (hin : inTileIdx < t) :
    tiledToFlat1D t tileIdx inTileIdx < numTiles * t := by
  simp only [tiledToFlat1D]
  have h1 : (tileIdx + 1) * t ≤ numTiles * t := Nat.mul_le_mul_right t htile
  rw [Nat.add_mul, Nat.one_mul] at h1
  omega

/-- Bundled 1D `logical_divide` bijection: `Fin numTiles × Fin t ≃ Fin (numTiles * t)`. -/
def logicalDivide1DFin (numTiles t : Nat) (p : Fin numTiles × Fin t) : Fin (numTiles * t) :=
  ⟨tiledToFlat1D t p.1.val p.2.val, tiledToFlat1D_lt numTiles t p.1.val p.2.val p.1.isLt p.2.isLt⟩

theorem logicalDivide1D_bijective (numTiles t : Nat) :
    Bijective (logicalDivide1DFin numTiles t) := by
  constructor
  · intro ⟨⟨a₁, ha₁⟩, ⟨b₁, hb₁⟩⟩ ⟨⟨a₂, ha₂⟩, ⟨b₂, hb₂⟩⟩ h
    have heq : tiledToFlat1D t a₁ b₁ = tiledToFlat1D t a₂ b₂ := congrArg Fin.val h
    have hinv := congrArg (flatToTiled1D t) heq
    rw [logicalDivide1D_left_inv t a₁ b₁ hb₁, logicalDivide1D_left_inv t a₂ b₂ hb₂] at hinv
    injection hinv with ha hb
    subst ha; subst hb; rfl
  · intro ⟨i, hi⟩
    have ht : 0 < t := by
      cases t with
      | zero => simp at hi
      | succ t' => exact Nat.succ_pos t'
    have hdiv : i / t < numTiles := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hi)
    have hmod : i % t < t := Nat.mod_lt i ht
    refine ⟨(⟨i / t, hdiv⟩, ⟨i % t, hmod⟩), Fin.ext ?_⟩
    exact logicalDivide1D_right_inv t i

/-! ## 2D Tiled Logical Divide Soundness -/

/-- 2D tiled coordinate `((tm, tn), (rm, rn))` to global 2D coordinate `(r, c)`. -/
def tiledToGlobal2D (bm bn : Nat) (tileCoord inTileCoord : Nat × Nat) : Nat × Nat :=
  (tileCoord.1 * bm + inTileCoord.1, tileCoord.2 * bn + inTileCoord.2)

/-- Global 2D coordinate `(r, c)` to tiled coordinate `((tm, tn), (rm, rn))`. -/
def globalToTiled2D (bm bn : Nat) (coord : Nat × Nat) : (Nat × Nat) × (Nat × Nat) :=
  ((coord.1 / bm, coord.2 / bn), (coord.1 % bm, coord.2 % bn))

theorem logicalDivide2D_left_inv (bm bn tm tn rm rn : Nat) (hrm : rm < bm) (hrn : rn < bn) :
    globalToTiled2D bm bn (tiledToGlobal2D bm bn (tm, tn) (rm, rn)) = ((tm, tn), (rm, rn)) := by
  have h1 := logicalDivide1D_left_inv bm tm rm hrm
  have h2 := logicalDivide1D_left_inv bn tn rn hrn
  simp only [flatToTiled1D, tiledToFlat1D, Prod.mk.injEq] at h1 h2
  simp only [globalToTiled2D, tiledToGlobal2D, Prod.mk.injEq]
  exact ⟨⟨h1.1, h2.1⟩, ⟨h1.2, h2.2⟩⟩

theorem logicalDivide2D_right_inv (bm bn r c : Nat) :
    let t := globalToTiled2D bm bn (r, c)
    tiledToGlobal2D bm bn t.1 t.2 = (r, c) := by
  simp only [globalToTiled2D, tiledToGlobal2D, Prod.mk.injEq]
  exact ⟨logicalDivide1D_right_inv bm r, logicalDivide1D_right_inv bn c⟩

/-- Tiled 2D layout evaluation decomposes cleanly into tile-origin offset + in-tile offset. -/
theorem tiled2D_eval_decompose (L : Layout2D) (bm bn tm tn rm rn : Nat) :
    let g := tiledToGlobal2D bm bn (tm, tn) (rm, rn)
    eval2D L g.1 g.2 = eval2D L (tm * bm) (tn * bn) + eval2D L rm rn := by
  simp only [tiledToGlobal2D, eval2D, Nat.add_mul]
  omega

end TileLayout
