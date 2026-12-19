# tile-layout-compiler

Ground-up **CuTe Layout Algebra**, **Lean 4.15.0 formal proofs**, and **Tile-to-CUDA C++ compiler** for double-buffered, XOR-swizzled, `float4`-vectorized `TiledGEMM` and `FusedSwiGLUGEMM` kernels.

## Components

- **`src/tile_compiler/layout.py`** — Hierarchical `Layout(shape, stride)`, `size`, `cosize`, `eval`, `coalesce`, `complement`, `composition`, `logical_divide`, and XOR `Swizzle(B, M, S)`.
- **`proofs/TileLayout/`** — Init-only Lean 4.15.0 formal proofs (zero `sorry`, zero custom axioms):
  - `Basic.lean`: `rowMajorToFin_bijective`, `colMajorToFin_bijective`, `coalesce_colMajor_sound`, `coalesce_rowMajor_sound`, arbitrary-rank `coalesceModes_sound`.
  - `Swizzle.lean`: `swizzle_involution`, `swizzle_bijective`, `bankOf_swizzle_tileAddr`, `swizzle_col_distinct_banks`.
  - `Divide.lean`: `logicalDivide1D_bijective`, `logicalDivide2D_left_inv`, `logicalDivide2D_right_inv`, `tiled2D_eval_decompose`.
- **`src/tile_compiler/codegen.py`** — Emits standalone CUDA C++ (`BM=64, BN=64, BK=16, TM=4, TN=4, stages=2`) with bank-conflict-free swizzled shared memory, `float4` loads/stores, and fused `silu(X @ W1) * (X @ W2)` register epilogue.
- **`notebooks/tile_compiler_colab_bench.ipynb`** — Self-contained Colab GPU benchmark (`sm_75`/`sm_80`/`sm_89`/`sm_90`) comparing the compiled fused kernel against PyTorch eager and `torch.compile`.

## Quick Verification

```bash
# 1. Verify Lean 4 proofs (zero sorry / standard axioms only)
cd proofs && lake build

# 2. Run Python layout algebra, C swizzle parity, and numerical simulation tests
pytest -v
```
