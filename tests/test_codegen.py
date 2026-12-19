"""Tests for Tile-to-CUDA codegen: structure, C swizzle parity via gcc, and numerical parity."""

import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tile_compiler import FusedSwiGLUGEMM, TileConfig, TiledGEMM, compile_kernel


def _check_balanced_braces(src: str) -> None:
    depth = 0
    for ch in src:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            assert depth >= 0
    assert depth == 0


def test_codegen_structure_and_invariants():
    gemm_src = compile_kernel(TiledGEMM())
    swiglu_src = compile_kernel(FusedSwiGLUGEMM())

    for src, launch_fn in [
        (gemm_src, "launch_tiled_gemm_f32"),
        (swiglu_src, "launch_fused_swiglu_gemm_f32"),
    ]:
        _check_balanced_braces(src)
        assert "__global__ void __launch_bounds__(THREADS_PER_BLOCK, 2)" in src
        assert "swizzle_a(" in src
        assert "swizzle_b(" in src
        assert "__shared__ __align__(16)" in src
        assert "float4" in src
        assert "fmaf(" in src
        assert f'extern "C" void {launch_fn}(' in src

    assert "expf(-g)" in swiglu_src
    assert "B1s[STAGES]" in swiglu_src and "B2s[STAGES]" in swiglu_src


def test_emitted_c_swizzle_bit_exact_parity():
    """Compile the exact emitted C swizzle expressions with gcc and verify bit-exact parity."""
    gcc = shutil.which("gcc")
    assert gcc is not None, "gcc must be available on box"

    tile = TileConfig()
    c_src = f"""
int c_swizzle_a(int idx) {{ return {tile.swizzle_a.c_expr("idx")}; }}
int c_swizzle_b(int idx) {{ return {tile.swizzle_b.c_expr("idx")}; }}
"""
    with tempfile.TemporaryDirectory() as td:
        src_path = Path(td) / "swz.c"
        so_path = Path(td) / "swz.so"
        src_path.write_text(c_src)
        proc = subprocess.run(
            [gcc, "-O2", "-shared", "-fPIC", str(src_path), "-o", str(so_path)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"gcc failed: {proc.stderr}"
        lib = ctypes.CDLL(str(so_path))
        lib.c_swizzle_a.argtypes = [ctypes.c_int]
        lib.c_swizzle_a.restype = ctypes.c_int
        lib.c_swizzle_b.argtypes = [ctypes.c_int]
        lib.c_swizzle_b.restype = ctypes.c_int

        for idx in range(tile.bm * tile.bk):
            assert lib.c_swizzle_a(idx) == tile.swizzle_a(idx)
            assert lib.c_swizzle_a(lib.c_swizzle_a(idx)) == idx
        for idx in range(tile.bk * tile.bn):
            assert lib.c_swizzle_b(idx) == tile.swizzle_b(idx)
            assert lib.c_swizzle_b(lib.c_swizzle_b(idx)) == idx


def _simulate_tiled_gemm_swizzled(A: np.ndarray, B: np.ndarray, tile: TileConfig) -> np.ndarray:
    M, K = A.shape
    _, N = B.shape
    BM, BN, BK = tile.bm, tile.bn, tile.bk
    swz_a, swz_b = tile.swizzle_a, tile.swizzle_b
    C = np.zeros((M, N), dtype=np.float32)
    num_k_tiles = (K + BK - 1) // BK

    for bm_idx in range(0, M, BM):
        for bn_idx in range(0, N, BN):
            As = np.zeros((tile.stages, BM * BK), dtype=np.float32)
            Bs = np.zeros((tile.stages, BK * BN), dtype=np.float32)
            acc = np.zeros((BM, BN), dtype=np.float32)
            for kt in range(num_k_tiles):
                cur = kt & (tile.stages - 1)
                k0 = kt * BK
                for r in range(BM):
                    gr = bm_idx + r
                    for c in range(BK):
                        gc = k0 + c
                        As[cur, swz_a(r * BK + c)] = A[gr, gc] if (gr < M and gc < K) else 0.0
                for r in range(BK):
                    gr = k0 + r
                    for c in range(BN):
                        gc = bn_idx + c
                        Bs[cur, swz_b(r * BN + c)] = B[gr, gc] if (gr < K and gc < N) else 0.0

                A_t = np.array([[As[cur, swz_a(r * BK + c)] for c in range(BK)] for r in range(BM)], dtype=np.float32)
                B_t = np.array([[Bs[cur, swz_b(r * BN + c)] for c in range(BN)] for r in range(BK)], dtype=np.float32)
                acc += A_t @ B_t

            m_end, n_end = min(bm_idx + BM, M), min(bn_idx + BN, N)
            C[bm_idx:m_end, bn_idx:n_end] = acc[: m_end - bm_idx, : n_end - bn_idx]
    return C


def _simulate_fused_swiglu_swizzled(
    X: np.ndarray, W1: np.ndarray, W2: np.ndarray, tile: TileConfig
) -> np.ndarray:
    """Exact CPU simulation of our swizzled, double-buffered FusedSwiGLUGEMM algorithm."""
    M, K = X.shape
    _, N = W1.shape
    BM, BN, BK = tile.bm, tile.bn, tile.bk
    swz_a, swz_b = tile.swizzle_a, tile.swizzle_b

    Y = np.zeros((M, N), dtype=np.float32)
    num_k_tiles = (K + BK - 1) // BK

    for bm_idx in range(0, M, BM):
        for bn_idx in range(0, N, BN):
            As = np.zeros((tile.stages, BM * BK), dtype=np.float32)
            B1s = np.zeros((tile.stages, BK * BN), dtype=np.float32)
            B2s = np.zeros((tile.stages, BK * BN), dtype=np.float32)
            acc1 = np.zeros((BM, BN), dtype=np.float32)
            acc2 = np.zeros((BM, BN), dtype=np.float32)

            for kt in range(num_k_tiles):
                cur = kt & (tile.stages - 1)
                k0 = kt * BK
                for r in range(BM):
                    gr = bm_idx + r
                    for c in range(BK):
                        gc = k0 + c
                        As[cur, swz_a(r * BK + c)] = X[gr, gc] if (gr < M and gc < K) else 0.0
                for r in range(BK):
                    gr = k0 + r
                    for c in range(BN):
                        gc = bn_idx + c
                        B1s[cur, swz_b(r * BN + c)] = W1[gr, gc] if (gr < K and gc < N) else 0.0
                        B2s[cur, swz_b(r * BN + c)] = W2[gr, gc] if (gr < K and gc < N) else 0.0

                A_t = np.array([[As[cur, swz_a(r * BK + c)] for c in range(BK)] for r in range(BM)], dtype=np.float32)
                B1_t = np.array([[B1s[cur, swz_b(r * BN + c)] for c in range(BN)] for r in range(BK)], dtype=np.float32)
                B2_t = np.array([[B2s[cur, swz_b(r * BN + c)] for c in range(BN)] for r in range(BK)], dtype=np.float32)

                acc1 += A_t @ B1_t
                acc2 += A_t @ B2_t

            silu = acc1 / (1.0 + np.exp(-acc1))
            out_tile = silu * acc2
            m_end, n_end = min(bm_idx + BM, M), min(bn_idx + BN, N)
            Y[bm_idx:m_end, bn_idx:n_end] = out_tile[: m_end - bm_idx, : n_end - bn_idx]

    return Y


@pytest.mark.parametrize("shape", [(64, 32, 64), (37, 29, 53)])
def test_tiled_gemm_numerical_parity(shape):
    M, K, N = shape
    rng = np.random.default_rng(7)
    A = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
    B = (rng.standard_normal((K, N)) * 0.25).astype(np.float32)
    got = _simulate_tiled_gemm_swizzled(A, B, TileConfig())
    ref = A @ B
    assert float(np.max(np.abs(got - ref))) < 1e-5


@pytest.mark.parametrize("shape", [(64, 32, 64), (37, 29, 53)])
def test_fused_swiglu_numerical_parity(shape):
    M, K, N = shape
    rng = np.random.default_rng(42)
    X = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
    W1 = (rng.standard_normal((K, N)) * 0.25).astype(np.float32)
    W2 = (rng.standard_normal((K, N)) * 0.25).astype(np.float32)

    got = _simulate_fused_swiglu_swizzled(X, W1, W2, TileConfig())
    g = X @ W1
    u = X @ W2
    ref = (g / (1.0 + np.exp(-g))) * u
    assert float(np.max(np.abs(got - ref))) < 1e-5
