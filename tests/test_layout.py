"""Unit tests for CuTe Layout Algebra and XOR Swizzle."""

import pytest
from tile_compiler import (
    ComposedLayout,
    Layout,
    Swizzle,
    coalesce,
    complement,
    composition,
    logical_divide,
)


def test_row_and_col_major_bijectivity():
    for m, n in [(1, 1), (4, 8), (7, 5), (16, 16)]:
        rm = Layout.row_major(m, n)
        cm = Layout.col_major(m, n)
        assert rm.size == m * n and rm.cosize == m * n
        assert cm.size == m * n and cm.cosize == m * n

        rm_vals = {rm((r, c)) for r in range(m) for c in range(n)}
        cm_vals = {cm((r, c)) for r in range(m) for c in range(n)}
        assert rm_vals == set(range(m * n))
        assert cm_vals == set(range(m * n))


def test_coalesce_preserves_evaluation():
    layouts = [
        Layout((4, 8), (1, 4)),
        Layout((2, (4, 3)), (1, (2, 8))),
        Layout((4, 1, 8), (2, 99, 8)),
        Layout((4, 8, 2), (2, 8, 64)),
        Layout((4, 8), (8, 1)),  # non-coalescible in col-major
    ]
    for L in layouts:
        C = coalesce(L)
        assert C.size == L.size
        for i in range(L.size):
            assert C(i) == L(i), f"Mismatch at i={i} for {L} -> {C}"

    assert coalesce(Layout((4, 8), (1, 4))) == Layout(32, 1)
    assert coalesce(Layout((2, (4, 3)), (1, (2, 8)))) == Layout(24, 1)


def test_composition_semantic_equivalence():
    cases = [
        (Layout((4, 8), (1, 4)), Layout((2, 4), (2, 8))),
        (Layout((6, 2), (8, 2)), Layout((4, 3), (3, 1))),
        (Layout((8, 4), (1, 8)), Layout(16, 2)),
        (Layout((4, 4, 4), (1, 4, 16)), Layout((2, 8), (1, 4))),
    ]
    for A, B in cases:
        C = composition(A, B)
        assert C.size == B.size
        for i in range(B.size):
            assert C(i) == A(B(i)), f"Mismatch at i={i}: ({A} o {B})({i})={C(i)} != {A(B(i))}"


def test_logical_divide_1d_and_2d():
    # 1D divide
    L1 = Layout(32, 2)
    D1 = logical_divide(L1, 8)
    assert D1.size == 32
    seen = set()
    for tile_idx in range(4):
        for in_tile in range(8):
            off = D1((in_tile, tile_idx))
            assert off == L1(tile_idx * 8 + in_tile)
            seen.add(off)
    assert len(seen) == 32

    # 2D divide
    M, N, bm, bn = 16, 24, 4, 8
    L2 = Layout.row_major(M, N)
    D2 = logical_divide(L2, (bm, bn))
    assert D2.size == M * N
    offsets = set()
    for tm in range(M // bm):
        for tn in range(N // bn):
            for rm in range(bm):
                for rn in range(bn):
                    off = D2(((rm, tm), (rn, tn)))
                    assert off == L2((tm * bm + rm, tn * bn + rn))
                    offsets.add(off)
    assert offsets == set(range(M * N))


def test_swizzle_involution_bijectivity_and_bank_conflict_freedom():
    for B, M, S in [(2, 2, 2), (3, 2, 3), (3, 2, 4), (3, 0, 3), (4, 1, 4)]:
        swz = Swizzle(B, M, S)
        domain = 1 << (B + M + S)
        imgs = set()
        for x in range(domain):
            y = swz(x)
            assert swz(y) == x, f"Not an involution at x={x} for {swz}"
            imgs.add(y)
        assert imgs == set(range(domain))

        # Bank-conflict-free column access: fixed col c, varying row r in 0..2^B-1
        for c in range(1 << B):
            banks = set()
            for r in range(1 << B):
                addr = (r << (M + S)) + (c << M)
                banks.add(swz.bank_of(swz(addr)))
            assert len(banks) == (1 << B), f"Bank conflict at col={c} for {swz}"

    with pytest.raises(ValueError):
        Swizzle(B=4, M=2, S=3)


def test_composed_layout_with_swizzle():
    swz = Swizzle(B=2, M=2, S=2)
    smem = Layout.row_major(64, 16)
    comp = ComposedLayout(swz, smem)
    seen = {comp((r, c)) for r in range(64) for c in range(16)}
    assert seen == set(range(64 * 16))
