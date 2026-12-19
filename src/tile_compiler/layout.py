"""CuTe Layout Algebra and XOR Swizzle engine.

Implements hierarchical shapes/strides, col-major coordinate decomposition,
coalesce, complement, functional composition, logical_divide, and XOR Swizzle<B, M, S>.
Core algebraic invariants are formally proved in proofs/TileLayout/*.lean (Lean 4.15.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Union

IntTuple = Union[int, Tuple["IntTuple", ...]]


def is_int(x: IntTuple) -> bool:
    return isinstance(x, int)


def flatten(t: IntTuple) -> Tuple[int, ...]:
    if isinstance(t, int):
        return (t,)
    out: list[int] = []
    for item in t:
        out.extend(flatten(item))
    return tuple(out)


def product(t: IntTuple) -> int:
    acc = 1
    for v in flatten(t):
        acc *= v
    return acc


def rank(t: IntTuple) -> int:
    return 1 if isinstance(t, int) else len(t)


def compact_col_major(shape: IntTuple, current: int = 1) -> Tuple[IntTuple, int]:
    """Compute CuTe compact column-major stride for a hierarchical shape."""
    if isinstance(shape, int):
        return (0 if shape == 1 else current), current * shape
    strides = []
    for s in shape:
        st, current = compact_col_major(s, current)
        strides.append(st)
    return tuple(strides), current


def compact_row_major(shape: IntTuple) -> IntTuple:
    """Compute compact row-major stride for a 1D/2D/ND shape."""
    if isinstance(shape, int):
        return 0 if shape == 1 else 1
    rev_strides, _ = compact_col_major(tuple(reversed(shape)))
    return tuple(reversed(rev_strides))  # type: ignore[arg-type]


def idx2crd(idx: int, shape: IntTuple) -> IntTuple:
    """Decompose flat index into hierarchical coordinate (CuTe col-major order)."""
    if isinstance(shape, int):
        return idx % shape if shape > 0 else 0
    coords = []
    rem = idx
    for s in shape:
        sz = product(s)
        coords.append(idx2crd(rem % sz, s) if sz > 0 else 0)
        rem = rem // sz if sz > 0 else 0
    return tuple(coords)


def crd2idx(coord: IntTuple, shape: IntTuple, stride: IntTuple) -> int:
    """Evaluate hierarchical inner product <coord, stride>."""
    if isinstance(coord, int):
        if isinstance(shape, int):
            assert isinstance(stride, int)
            return coord * stride
        return crd2idx(idx2crd(coord, shape), shape, stride)
    assert isinstance(shape, tuple) and isinstance(stride, tuple)
    if len(coord) != len(shape) or len(shape) != len(stride):
        raise ValueError(f"Rank mismatch: coord={coord}, shape={shape}, stride={stride}")
    return sum(crd2idx(c, s, d) for c, s, d in zip(coord, shape, stride))


@dataclass(frozen=True)
class Layout:
    """Hierarchical CuTe Layout L = (shape : stride)."""

    shape: IntTuple
    stride: IntTuple | None = None

    def __post_init__(self) -> None:
        if self.stride is None:
            st, _ = compact_col_major(self.shape)
            object.__setattr__(self, "stride", st)
        self._validate_congruent(self.shape, self.stride)

    @staticmethod
    def _validate_congruent(shape: IntTuple, stride: IntTuple | None) -> None:
        assert stride is not None
        if isinstance(shape, int) and isinstance(stride, int):
            if shape < 0:
                raise ValueError(f"Negative shape: {shape}")
            return
        if isinstance(shape, tuple) and isinstance(stride, tuple) and len(shape) == len(stride):
            for s, d in zip(shape, stride):
                Layout._validate_congruent(s, d)
            return
        raise ValueError(f"Shape {shape} and stride {stride} are not congruent")

    @classmethod
    def row_major(cls, *dims: int) -> "Layout":
        shape: IntTuple = dims[0] if len(dims) == 1 else tuple(dims)
        return cls(shape, compact_row_major(shape))

    @classmethod
    def col_major(cls, *dims: int) -> "Layout":
        shape: IntTuple = dims[0] if len(dims) == 1 else tuple(dims)
        st, _ = compact_col_major(shape)
        return cls(shape, st)

    @property
    def size(self) -> int:
        return product(self.shape)

    @property
    def cosize(self) -> int:
        assert self.stride is not None
        shapes = flatten(self.shape)
        strides = flatten(self.stride)
        if any(s == 0 for s in shapes):
            return 0
        return 1 + sum((s - 1) * d for s, d in zip(shapes, strides))

    def eval(self, coord: IntTuple) -> int:
        assert self.stride is not None
        return crd2idx(coord, self.shape, self.stride)

    def __call__(self, coord: IntTuple) -> int:
        return self.eval(coord)

    def modes(self) -> Tuple[Tuple[int, int], ...]:
        assert self.stride is not None
        return tuple(zip(flatten(self.shape), flatten(self.stride)))

    def coalesce(self) -> "Layout":
        return coalesce(self)

    def compose(self, other: "Layout") -> "Layout":
        return composition(self, other)

    def logical_divide(self, tiler: Union["Layout", int, Tuple[Union["Layout", int], ...]]) -> "Layout":
        return logical_divide(self, tiler)

    def __repr__(self) -> str:
        return f"Layout({self.shape}:{self.stride})"


def coalesce(layout: Layout) -> Layout:
    """CuTe coalesce: merge adjacent contiguous modes while preserving flat evaluation."""
    modes = layout.modes()
    if not modes:
        return Layout(1, 0)

    acc_s, acc_d = modes[0]
    merged: list[Tuple[int, int]] = []

    for s, d in modes[1:]:
        if s == 1:
            continue
        if acc_s == 1:
            acc_s, acc_d = s, d
        elif d == acc_s * acc_d:
            acc_s = acc_s * s
        else:
            merged.append((acc_s, acc_d))
            acc_s, acc_d = s, d

    if acc_s == 1:
        acc_d = 0
    merged.append((acc_s, acc_d))

    if len(merged) == 1:
        return Layout(merged[0][0], merged[0][1])
    return Layout(tuple(m[0] for m in merged), tuple(m[1] for m in merged))


def _compose_1d(a_coalesced: Layout, b_shape: int, b_stride: int) -> Layout:
    """Compute functional composition A ∘ (b_shape : b_stride) for 1D B."""
    if b_shape == 1:
        return Layout(1, 0)
    if b_stride == 0:
        return Layout(b_shape, 0)

    a_modes = a_coalesced.modes()
    rem_shape = b_shape
    rem_stride = b_stride
    out_shapes: list[int] = []
    out_strides: list[int] = []

    for s, d in a_modes[:-1]:
        if rem_stride >= s:
            if rem_stride % s != 0:
                raise ValueError(
                    f"Non-divisible stride {rem_stride} across mode size {s} in {a_coalesced}"
                )
            rem_stride //= s
            continue

        if s % rem_stride != 0:
            raise ValueError(
                f"Stride {rem_stride} does not divide mode size {s} in {a_coalesced}"
            )
        new_s = s // rem_stride
        new_d = rem_stride * d
        if rem_shape <= new_s:
            out_shapes.append(rem_shape)
            out_strides.append(new_d)
            rem_shape = 1
            break
        if rem_shape % new_s != 0:
            raise ValueError(
                f"Remaining shape {rem_shape} not divisible by mode capacity {new_s}"
            )
        out_shapes.append(new_s)
        out_strides.append(new_d)
        rem_shape //= new_s
        rem_stride = 1

    if rem_shape > 1:
        _, last_d = a_modes[-1]
        out_shapes.append(rem_shape)
        out_strides.append(rem_stride * last_d)

    if len(out_shapes) == 1:
        return Layout(out_shapes[0], out_strides[0])
    return coalesce(Layout(tuple(out_shapes), tuple(out_strides)))


def composition(a: Layout, b: Layout) -> Layout:
    """CuTe functional composition (A ∘ B)(i) = A(B(i))."""
    a_coal = coalesce(a)

    def _rec(b_shape: IntTuple, b_stride: IntTuple) -> Tuple[IntTuple, IntTuple]:
        if isinstance(b_shape, int):
            assert isinstance(b_stride, int)
            res = _compose_1d(a_coal, b_shape, b_stride)
            assert res.stride is not None
            return res.shape, res.stride
        assert isinstance(b_stride, tuple)
        shapes = []
        strides = []
        for s, d in zip(b_shape, b_stride):
            rs, rd = _rec(s, d)
            shapes.append(rs)
            strides.append(rd)
        return tuple(shapes), tuple(strides)

    assert b.stride is not None
    sh, st = _rec(b.shape, b.stride)
    return Layout(sh, st)


def complement(layout: Layout, cotarget: int) -> Layout:
    """CuTe complement layout: fills gaps in codomain up to cotarget."""
    modes = [(s, d) for s, d in coalesce(layout).modes() if s > 1 and d > 0]
    modes.sort(key=lambda x: x[1])

    out_shapes: list[int] = []
    out_strides: list[int] = []
    cur_stride = 1

    for s, d in modes:
        if d > cur_stride:
            if d % cur_stride != 0:
                raise ValueError(f"Complement gap not divisible: d={d}, cur_stride={cur_stride}")
            out_shapes.append(d // cur_stride)
            out_strides.append(cur_stride)
        cur_stride = s * d

    if cotarget > cur_stride:
        rest = (cotarget + cur_stride - 1) // cur_stride
        out_shapes.append(rest)
        out_strides.append(cur_stride)

    if not out_shapes:
        return Layout(1, 0)
    if len(out_shapes) == 1:
        return Layout(out_shapes[0], out_strides[0])
    return coalesce(Layout(tuple(out_shapes), tuple(out_strides)))


def logical_divide(
    layout: Layout,
    tiler: Union[Layout, int, Tuple[Union[Layout, int], ...]],
) -> Layout:
    """CuTe logical_divide: split layout into (in_tile_mode, rest_of_tiles_mode).

    - For a Layout or int tiler: A ∘ (B, complement(B, size(A))).
    - For a tuple tiler (t0, t1, ...): applies logical_divide mode-by-mode.
    """
    if isinstance(tiler, int):
        tiler = Layout(tiler, 1)

    if isinstance(tiler, Layout):
        comp = complement(tiler, layout.size)
        assert tiler.stride is not None and comp.stride is not None
        combined = Layout((tiler.shape, comp.shape), (tiler.stride, comp.stride))
        return composition(layout, combined)

    if isinstance(tiler, tuple):
        if not isinstance(layout.shape, tuple) or not isinstance(layout.stride, tuple):
            raise ValueError("Tuple tiler requires a multi-mode layout")
        if len(tiler) != len(layout.shape):
            raise ValueError(f"Tiler rank {len(tiler)} != layout rank {len(layout.shape)}")
        sub_layouts = [
            logical_divide(Layout(s, d), t)
            for s, d, t in zip(layout.shape, layout.stride, tiler)
        ]
        return Layout(
            tuple(sub.shape for sub in sub_layouts),
            tuple(sub.stride for sub in sub_layouts),  # type: ignore[arg-type]
        )

    raise TypeError(f"Unsupported tiler type: {type(tiler)}")


@dataclass(frozen=True)
class Swizzle:
    """CuTe Swizzle<B, M, S> XOR bank-conflict-free permutation.

    Precondition B <= S guarantees involution (swizzle(swizzle(x)) == x),
    bijectivity, and distinct banks across column reads (proved in Swizzle.lean).
    """

    B: int
    M: int
    S: int

    def __post_init__(self) -> None:
        if self.B < 0 or self.M < 0 or self.S < 0:
            raise ValueError(f"Swizzle parameters must be non-negative: {self}")
        if self.B > self.S:
            raise ValueError(
                f"Swizzle requires B <= S for involution/bijectivity; got B={self.B}, S={self.S}"
            )

    @property
    def bit_mask(self) -> int:
        return (1 << self.B) - 1

    def __call__(self, offset: int) -> int:
        return offset ^ (((offset >> (self.M + self.S)) & self.bit_mask) << self.M)

    def bank_of(self, addr: int) -> int:
        """Bank index for 2^B banks of width 2^M elements."""
        return (addr >> self.M) & self.bit_mask

    def c_expr(self, var: str) -> str:
        """Emit exact C++/CUDA inline expression matching Lean 4 TileLayout.swizzle."""
        return f"(({var}) ^ (((({var}) >> {self.M + self.S}) & {self.bit_mask}) << {self.M}))"


@dataclass(frozen=True)
class ComposedLayout:
    """Swizzled layout: (swizzle ∘ layout)(coord) = swizzle(layout(coord))."""

    swizzle: Swizzle
    layout: Layout

    def __call__(self, coord: IntTuple) -> int:
        return self.swizzle(self.layout(coord))
