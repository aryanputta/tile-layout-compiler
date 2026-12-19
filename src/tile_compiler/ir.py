"""High-level Tile IR specifications for the Tile-to-CUDA compiler."""

from __future__ import annotations

from dataclasses import dataclass

from .layout import Layout, Swizzle


@dataclass(frozen=True)
class TileConfig:
    """Tile sizes, thread-tile sizes, pipeline stages, and shared-memory swizzles."""

    bm: int = 64
    bn: int = 64
    bk: int = 16
    tm: int = 4
    tn: int = 4
    stages: int = 2
    swizzle_a: Swizzle = Swizzle(B=2, M=2, S=2)  # 64 x 16 float tile (row stride 16, float4 unit 4)
    swizzle_b: Swizzle = Swizzle(B=3, M=2, S=4)  # 16 x 64 float tile (row stride 64, float4 unit 4)

    def __post_init__(self) -> None:
        if self.bm % self.tm != 0 or self.bn % self.tn != 0:
            raise ValueError("Block tile must be divisible by thread tile")
        if self.bk % 4 != 0 or self.bn % 4 != 0:
            raise ValueError("BK and BN must be multiples of 4 for float4 vectorization")
        if self.stages < 1 or self.stages > 2:
            raise ValueError("stages must be 1 or 2")
        if self.threads_per_block != (self.bm * self.bk) // 4:
            raise ValueError(
                f"Expected threads_per_block ({self.threads_per_block}) == (BM*BK)/4 ({(self.bm * self.bk) // 4}) "
                "for 1 float4 load per thread"
            )
        if self.threads_per_block != (self.bk * self.bn) // 4:
            raise ValueError(
                f"Expected threads_per_block ({self.threads_per_block}) == (BK*BN)/4 ({(self.bk * self.bn) // 4}) "
                "for 1 float4 load per thread"
            )

    @property
    def threads_y(self) -> int:
        return self.bm // self.tm

    @property
    def threads_x(self) -> int:
        return self.bn // self.tn

    @property
    def threads_per_block(self) -> int:
        return self.threads_y * self.threads_x

    @property
    def smem_layout_a(self) -> Layout:
        return Layout.row_major(self.bm, self.bk)

    @property
    def smem_layout_b(self) -> Layout:
        return Layout.row_major(self.bk, self.bn)


@dataclass(frozen=True)
class TiledGEMM:
    """C[M, N] = A[M, K] @ B[K, N] with swizzled double-buffered shared memory."""

    name: str = "tiled_gemm_f32"
    tile: TileConfig = TileConfig()


@dataclass(frozen=True)
class FusedSwiGLUGEMM:
    """Y[M, N] = silu(X[M, K] @ W1[K, N]) * (X[M, K] @ W2[K, N]).

    Loads X once per K-tile, reuses it across W1 and W2, and fuses SiLU * Up
    directly in registers before writing Y once to global memory.
    """

    name: str = "fused_swiglu_gemm_f32"
    tile: TileConfig = TileConfig()
