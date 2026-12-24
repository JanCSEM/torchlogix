"""Fused per-tree LUT kernels in Triton (Stage 3, bake-off candidate "triton").

One program = one kernel index k and BLOCK items (b, q) = (sample, pooled position). It
loads the 2^D leaves of the tree through the static gather table, evaluates the D levels
in registers, takes the max over the pool window (WIN positions, row-major, first max
wins like F.max_pool) and writes only the root. Backward recomputes the interior from
the re-read leaves of the arg-max position only; grad_W is reduced per program and
atomically added, grad_x is atomically added (fp32).

Compiled with enable_fp_fusion=False so the fp32 forward keeps the reference operation
order without FMA contraction (bitwise equal to weighted_light_basis_sum_2).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _lut(a, b, w0, w1, w2, w3):
    return (((w0 * ((1.0 - a) * (1.0 - b)) + w1 * ((1.0 - a) * b))
             + w2 * (a * (1.0 - b))) + w3 * (a * b))


@triton.jit
def _lw(w_ptr, k, K, lvl: tl.constexpr, S0: tl.constexpr, e: tl.constexpr):
    """Weights entry e of every node of level lvl for kernel k, shape [1, S0 >> lvl]."""
    n = tl.arange(0, S0 >> lvl)
    off = (2 * S0 - 2 * (S0 >> lvl)) * K * 4
    return tl.load(w_ptr + off + (n * K + k) * 4 + e)[None, :]


@triton.jit
def _level0(a, b, w_ptr, k, K, S0: tl.constexpr, BINARY: tl.constexpr):
    w0 = _lw(w_ptr, k, K, 0, S0, 0)
    w1 = _lw(w_ptr, k, K, 0, S0, 1)
    w2 = _lw(w_ptr, k, K, 0, S0, 2)
    w3 = _lw(w_ptr, k, K, 0, S0, 3)
    if BINARY:
        return tl.where(a != 0, tl.where(b != 0, w3, w2), tl.where(b != 0, w1, w0))
    else:
        return _lut(a, b, w0, w1, w2, w3)


@triton.jit
def _pair_level(out, w_ptr, k, K, lvl: tl.constexpr, S0: tl.constexpr, BLOCK: tl.constexpr):
    v = tl.reshape(out, [BLOCK, S0 >> lvl, 2])
    a, b = tl.split(v)
    return _lut(a, b, _lw(w_ptr, k, K, lvl, S0, 0), _lw(w_ptr, k, K, lvl, S0, 1),
                _lw(w_ptr, k, K, lvl, S0, 2), _lw(w_ptr, k, K, lvl, S0, 3))


@triton.jit
def _load_leaves(x_ptr, leaf_ptr, leaf_t_ptr, thr_ptr, tstride, b, k, p, ok, P, Nsrc,
                 S0: tl.constexpr, BINARY: tl.constexpr, FOLD: tl.constexpr):
    f = tl.arange(0, S0)
    lbase = leaf_ptr + ((k * P + p) * 2) * S0
    m = ok[:, None]
    la = tl.load(lbase[:, None] + f[None, :], mask=m, other=0)
    lb = tl.load(lbase[:, None] + S0 + f[None, :], mask=m, other=0)
    xb = x_ptr + b.to(tl.int64)[:, None] * Nsrc
    if FOLD:
        # H030 fold: x is the RAW fp32 input; the leaf is the bit  x[raw] > thr[t]  (la = raw
        # element, -1 = padding -> bit 0), the compare the materialised thermometer does.
        tbase = leaf_t_ptr + ((k * P + p) * 2) * S0
        ta = tl.load(tbase[:, None] + f[None, :], mask=m, other=0)
        tb = tl.load(tbase[:, None] + S0 + f[None, :], mask=m, other=0)
        trow = thr_ptr + b.to(tl.int64)[:, None] * tstride
        oka = m & (la >= 0)
        okb = m & (lb >= 0)
        xa = tl.load(xb + la, mask=oka, other=0.0)
        xc = tl.load(xb + lb, mask=okb, other=0.0)
        ha = tl.load(trow + ta, mask=oka, other=0.0)
        hc = tl.load(trow + tb, mask=okb, other=0.0)
        a = ((xa > ha) & oka).to(tl.uint8)
        c = ((xc > hc) & okb).to(tl.uint8)
    else:
        a = tl.load(xb + la, mask=m, other=0)
        c = tl.load(xb + lb, mask=m, other=0)
        if not BINARY:
            a = a.to(tl.float32)
            c = c.to(tl.float32)
    return a, c, la, lb


@triton.jit
def _tree_root(x_ptr, leaf_ptr, leaf_t_ptr, thr_ptr, tstride, w_ptr, b, k, p, ok, K, P, Nsrc,
               D: tl.constexpr, BINARY: tl.constexpr, FOLD: tl.constexpr, BLOCK: tl.constexpr):
    S0: tl.constexpr = 1 << (D - 1)
    a, c, la, lb = _load_leaves(x_ptr, leaf_ptr, leaf_t_ptr, thr_ptr, tstride, b, k, p, ok, P,
                                Nsrc, S0, BINARY, FOLD)
    out = _level0(a, c, w_ptr, k, K, S0, BINARY)
    for lvl in tl.static_range(1, D):
        out = _pair_level(out, w_ptr, k, K, lvl, S0, BLOCK)
    return tl.reshape(out, [BLOCK])


@triton.jit
def _fwd_kernel(x_ptr, leaf_ptr, pos_ptr, w_ptr, y_ptr, arg_ptr, B, K, P, Q, Nsrc,
                leaf_t_ptr, thr_ptr, tstride,
                D: tl.constexpr, WIN: tl.constexpr, BINARY: tl.constexpr,
                OUT_BF16: tl.constexpr, STORE_ARG: tl.constexpr, FOLD: tl.constexpr,
                BLOCK: tl.constexpr):
    k = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = i < B * Q
    b = i // Q
    q = i % Q
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    arg = tl.zeros([BLOCK], dtype=tl.int32)
    for j in tl.static_range(WIN):
        p = tl.load(pos_ptr + q * WIN + j, mask=valid, other=-1)
        ok = valid & (p >= 0)
        root = _tree_root(x_ptr, leaf_ptr, leaf_t_ptr, thr_ptr, tstride, w_ptr, b, k, p, ok, K,
                          P, Nsrc, D, BINARY, FOLD, BLOCK)
        # same rule as max_pool2d: first max on ties, a NaN always replaces (propagates)
        upd = ok & ((root > best) | (root != root))
        best = tl.where(upd, root, best)
        arg = tl.where(upd, j, arg)
    o = (b.to(tl.int64) * K + k) * Q + q
    if OUT_BF16:
        tl.store(y_ptr + o, best.to(tl.bfloat16), mask=valid)
    else:
        tl.store(y_ptr + o, best, mask=valid)
    if STORE_ARG:
        tl.store(arg_ptr + o, arg.to(tl.uint8), mask=valid)


@triton.jit
def _inputs_at(a0, c0, w_ptr, k, K, lvl: tl.constexpr, S0: tl.constexpr,
               BINARY: tl.constexpr, BLOCK: tl.constexpr):
    """(A, B) operand tiles of tree level lvl >= 1, recomputed from the leaves."""
    out = _level0(a0, c0, w_ptr, k, K, S0, BINARY)
    for m in tl.static_range(1, lvl):
        out = _pair_level(out, w_ptr, k, K, m, S0, BLOCK)
    v = tl.reshape(out, [BLOCK, S0 >> lvl, 2])
    a, b = tl.split(v)
    return a, b


@triton.jit
def _bwd_kernel(gy_ptr, x_ptr, leaf_ptr, pos_ptr, arg_ptr, w_ptr, gx_ptr, gw_ptr,
                B, K, P, Q, Nsrc, leaf_t_ptr, thr_ptr, tstride, gin_ptr,
                D: tl.constexpr, WIN: tl.constexpr, BINARY: tl.constexpr,
                NEED_GX: tl.constexpr, FOLD: tl.constexpr, GIN: tl.constexpr, BLOCK: tl.constexpr):
    S0: tl.constexpr = 1 << (D - 1)
    k = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = i < B * Q
    b = i // Q
    q = i % Q
    o = (b.to(tl.int64) * K + k) * Q + q
    if WIN > 1:
        j = tl.load(arg_ptr + o, mask=valid, other=0).to(tl.int32)
    else:
        j = 0
    p = tl.load(pos_ptr + q * WIN + j, mask=valid, other=-1)
    ok = valid & (p >= 0)
    g = tl.load(gy_ptr + o, mask=ok, other=0.0).to(tl.float32)[:, None]      # [BLOCK, 1]
    a0, c0, la, lb = _load_leaves(x_ptr, leaf_ptr, leaf_t_ptr, thr_ptr, tstride, b, k, p, ok, P,
                                  Nsrc, S0, BINARY, FOLD)
    for lvl in tl.static_range(D - 1, -1, -1):
        off = (2 * S0 - 2 * (S0 >> lvl)) * K * 4
        nn = tl.arange(0, (S0 >> lvl))
        gp = gw_ptr + off + (nn * K + k) * 4
        if lvl == 0:
            if GIN:
                # gradient of the two inputs of every level-0 gate at the arg-max position, written into a
                # zero-initialised (B, 2, K, P, S0) buffer (added, so windows that overlap sum)
                gw0 = _lw(w_ptr, k, K, 0, S0, 0)
                gw1 = _lw(w_ptr, k, K, 0, S0, 1)
                gw2 = _lw(w_ptr, k, K, 0, S0, 2)
                gw3 = _lw(w_ptr, k, K, 0, S0, 3)
                if BINARY:
                    fa = tl.where(a0 != 0, 1.0, 0.0)
                    fc = tl.where(c0 != 0, 1.0, 0.0)
                else:
                    fa = a0
                    fc = c0
                ia = g * ((gw2 - gw0) * (1.0 - fc) + (gw3 - gw1) * fc)
                ib = g * ((gw1 - gw0) * (1.0 - fa) + (gw3 - gw2) * fa)
                fidx = tl.arange(0, S0)
                gbase = (((b.to(tl.int64) * 2) * K + k) * P + p) * S0
                gptr = gin_ptr + gbase[:, None] + fidx[None, :]
                tl.atomic_add(gptr, ia, mask=ok[:, None])
                tl.atomic_add(gptr + K * P * S0, ib, mask=ok[:, None])
            if BINARY:
                pa = a0 != 0
                pb = c0 != 0
                na = a0 == 0
                nb = c0 == 0
                gz = g + tl.zeros([BLOCK, (S0 >> lvl)], dtype=tl.float32)
                zero = tl.zeros([BLOCK, (S0 >> lvl)], dtype=tl.float32)
                tl.atomic_add(gp + 0, tl.sum(tl.where(na & nb, gz, zero), axis=0))
                tl.atomic_add(gp + 1, tl.sum(tl.where(na & pb, gz, zero), axis=0))
                tl.atomic_add(gp + 2, tl.sum(tl.where(pa & nb, gz, zero), axis=0))
                tl.atomic_add(gp + 3, tl.sum(tl.where(pa & pb, gz, zero), axis=0))
            else:
                a = a0
                c = c0
                tl.atomic_add(gp + 0, tl.sum(g * ((1.0 - a) * (1.0 - c)), axis=0))
                tl.atomic_add(gp + 1, tl.sum(g * ((1.0 - a) * c), axis=0))
                tl.atomic_add(gp + 2, tl.sum(g * (a * (1.0 - c)), axis=0))
                tl.atomic_add(gp + 3, tl.sum(g * (a * c), axis=0))
                if NEED_GX:
                    w0 = _lw(w_ptr, k, K, 0, S0, 0)
                    w1 = _lw(w_ptr, k, K, 0, S0, 1)
                    w2 = _lw(w_ptr, k, K, 0, S0, 2)
                    w3 = _lw(w_ptr, k, K, 0, S0, 3)
                    ga = g * ((w2 - w0) * (1.0 - c) + (w3 - w1) * c)
                    gb = g * ((w1 - w0) * (1.0 - a) + (w3 - w2) * a)
                    xg = gx_ptr + b.to(tl.int64)[:, None] * Nsrc
                    tl.atomic_add(xg + la, ga, mask=ok[:, None])
                    tl.atomic_add(xg + lb, gb, mask=ok[:, None])
        else:
            a, c = _inputs_at(a0, c0, w_ptr, k, K, lvl, S0, BINARY, BLOCK)
            w0 = _lw(w_ptr, k, K, lvl, S0, 0)
            w1 = _lw(w_ptr, k, K, lvl, S0, 1)
            w2 = _lw(w_ptr, k, K, lvl, S0, 2)
            w3 = _lw(w_ptr, k, K, lvl, S0, 3)
            tl.atomic_add(gp + 0, tl.sum(g * ((1.0 - a) * (1.0 - c)), axis=0))
            tl.atomic_add(gp + 1, tl.sum(g * ((1.0 - a) * c), axis=0))
            tl.atomic_add(gp + 2, tl.sum(g * (a * (1.0 - c)), axis=0))
            tl.atomic_add(gp + 3, tl.sum(g * (a * c), axis=0))
            ga = g * ((w2 - w0) * (1.0 - c) + (w3 - w1) * c)
            gb = g * ((w1 - w0) * (1.0 - a) + (w3 - w2) * a)
            g = tl.reshape(tl.join(ga, gb), [BLOCK, 2 * (S0 >> lvl)])


def _block(depth: int) -> int:
    return 128 if depth <= 3 else 64


def _grid(k, items, block):
    g = (k, triton.cdiv(items, block))
    if g[1] > 65535:
        raise ValueError(f"{items} items / {block} per program exceeds the CUDA grid-y limit")
    return g


def fwd(x, leaf, pos, w, depth, binary, out_dtype, need_arg, fold=None):
    """`fold = (leaf_t, thr, tstride)`: x is the raw fp32 input and the leaves are computed
    in-kernel (see `_load_leaves`); None = the leaves are read from `x` as before."""
    b, nsrc = x.shape
    k, p = leaf.shape[0], leaf.shape[1]
    q, win = pos.shape
    y = torch.empty(b, k, q, dtype=out_dtype, device=x.device)
    store_arg = bool(need_arg and win > 1)
    arg = torch.empty(b, k, q, dtype=torch.uint8, device=x.device) if store_arg else \
        torch.empty(0, dtype=torch.uint8, device=x.device)
    block = _block(depth)
    grid = _grid(k, b * q, block)
    lt, thr, ts = fold if fold is not None else (None, None, 0)
    _fwd_kernel[grid](x, leaf, pos, w, y, arg, b, k, p, q, nsrc, lt, thr, ts,
                      D=depth, WIN=win, BINARY=binary, OUT_BF16=(out_dtype == torch.bfloat16),
                      STORE_ARG=store_arg, FOLD=fold is not None, BLOCK=block,
                      enable_fp_fusion=False)
    return y, arg


def bwd(gy, x, leaf, pos, arg, w, depth, binary, need_gx, fold=None, want_gin=False):
    """Returns (gx or None, gw), plus gin (B, 2, K, P, S0) when `want_gin` (see `reference.backward`)."""
    b, nsrc = x.shape
    k, p = leaf.shape[0], leaf.shape[1]
    q, win = pos.shape
    gw = torch.zeros_like(w, dtype=torch.float32)
    gx = torch.zeros(b, nsrc, dtype=torch.float32, device=x.device) if need_gx else \
        torch.empty(0, dtype=torch.float32, device=x.device)
    block = _block(depth)
    grid = _grid(k, b * q, block)
    lt, thr, ts = fold if fold is not None else (None, None, 0)
    gin = torch.zeros(b, 2, k, p, 1 << (depth - 1), dtype=torch.float32, device=x.device) if want_gin else None
    _bwd_kernel[grid](gy.contiguous(), x, leaf, pos, arg, w, gx, gw, b, k, p, q, nsrc,
                      lt, thr, ts, gin,
                      D=depth, WIN=win, BINARY=binary, NEED_GX=need_gx and not binary,
                      FOLD=fold is not None, GIN=want_gin, BLOCK=block, enable_fp_fusion=False)
    out = ((gx if need_gx and not binary else None), gw)
    return (*out, gin) if want_gin else out


# ----------------------------------------------------------------------------------
# Slot mixture: K single-gate (LUT2) slots per output channel, evaluated at every window
# position, weighted by the slot probabilities and summed in registers; the max over the
# pool window is taken on the mixture. One program = one channel n and BLOCK items (b, q).
# Only (B, N, Q) is written; backward recomputes the slot gates of the arg-max position.
# ----------------------------------------------------------------------------------

@triton.jit
def _slot_taps(x_ptr, leaf_ptr, kk, b, p, ok, P, Nsrc, BINARY: tl.constexpr):
    """Both taps of slot gate kk at position p for the items b; (la, lb) are the input indices."""
    lbase = leaf_ptr + (kk.to(tl.int64) * P + p) * 2
    la = tl.load(lbase, mask=ok, other=0)
    lb = tl.load(lbase + 1, mask=ok, other=0)
    xb = x_ptr + b.to(tl.int64) * Nsrc
    a = tl.load(xb + la, mask=ok, other=0)
    c = tl.load(xb + lb, mask=ok, other=0)
    if not BINARY:
        a = a.to(tl.float32)
        c = c.to(tl.float32)
    return a, c, la, lb


@triton.jit
def _slot_value(a, c, w0, w1, w2, w3, BINARY: tl.constexpr):
    if BINARY:
        return tl.where(a != 0, tl.where(c != 0, w3, w2), tl.where(c != 0, w1, w0))
    else:
        return _lut(a, c, w0, w1, w2, w3)


@triton.jit
def _slot_fwd_kernel(x_ptr, leaf_ptr, pos_ptr, w_ptr, pr_ptr, y_ptr, arg_ptr, B, N, P, Q, Nsrc,
                     K: tl.constexpr, WIN: tl.constexpr, BINARY: tl.constexpr,
                     STORE_ARG: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = i < B * Q
    b = i // Q
    q = i % Q
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    arg = tl.zeros([BLOCK], dtype=tl.int32)
    for j in tl.static_range(WIN):
        p = tl.load(pos_ptr + q * WIN + j, mask=valid, other=-1)
        ok = valid & (p >= 0)
        mix = tl.zeros([BLOCK], dtype=tl.float32)
        for s in tl.static_range(K):
            kk = s * N + n
            a, c, la, lb = _slot_taps(x_ptr, leaf_ptr, kk, b, p, ok, P, Nsrc, BINARY)
            y = _slot_value(a, c, tl.load(w_ptr + kk * 4), tl.load(w_ptr + kk * 4 + 1),
                            tl.load(w_ptr + kk * 4 + 2), tl.load(w_ptr + kk * 4 + 3), BINARY)
            mix = mix + tl.load(pr_ptr + kk) * y
        # same rule as max_pool2d: first max on ties, a NaN always replaces (propagates)
        upd = ok & ((mix > best) | (mix != mix))
        best = tl.where(upd, mix, best)
        arg = tl.where(upd, j, arg)
    o = (b.to(tl.int64) * N + n) * Q + q
    tl.store(y_ptr + o, best, mask=valid)
    if STORE_ARG:
        tl.store(arg_ptr + o, arg.to(tl.uint8), mask=valid)


@triton.jit
def _slot_bwd_kernel(gy_ptr, x_ptr, leaf_ptr, pos_ptr, arg_ptr, w_ptr, pr_ptr, gx_ptr, gw_ptr, gp_ptr,
                     B, N, P, Q, Nsrc, K: tl.constexpr, WIN: tl.constexpr, BINARY: tl.constexpr,
                     NEED_GX: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = i < B * Q
    b = i // Q
    q = i % Q
    o = (b.to(tl.int64) * N + n) * Q + q
    if WIN > 1:
        j = tl.load(arg_ptr + o, mask=valid, other=0).to(tl.int32)
    else:
        j = 0
    p = tl.load(pos_ptr + q * WIN + j, mask=valid, other=-1)
    ok = valid & (p >= 0)
    g = tl.load(gy_ptr + o, mask=ok, other=0.0).to(tl.float32)
    for s in tl.static_range(K):
        kk = s * N + n
        a, c, la, lb = _slot_taps(x_ptr, leaf_ptr, kk, b, p, ok, P, Nsrc, BINARY)
        w0 = tl.load(w_ptr + kk * 4)
        w1 = tl.load(w_ptr + kk * 4 + 1)
        w2 = tl.load(w_ptr + kk * 4 + 2)
        w3 = tl.load(w_ptr + kk * 4 + 3)
        y = _slot_value(a, c, w0, w1, w2, w3, BINARY)
        gs = g * tl.load(pr_ptr + kk)
        zero = tl.zeros([BLOCK], dtype=tl.float32)
        tl.atomic_add(gp_ptr + kk, tl.sum(g * y, axis=0))
        if BINARY:
            pa = a != 0
            pb = c != 0
            na = a == 0
            nb = c == 0
            tl.atomic_add(gw_ptr + kk * 4, tl.sum(tl.where(na & nb, gs, zero), axis=0))
            tl.atomic_add(gw_ptr + kk * 4 + 1, tl.sum(tl.where(na & pb, gs, zero), axis=0))
            tl.atomic_add(gw_ptr + kk * 4 + 2, tl.sum(tl.where(pa & nb, gs, zero), axis=0))
            tl.atomic_add(gw_ptr + kk * 4 + 3, tl.sum(tl.where(pa & pb, gs, zero), axis=0))
        else:
            tl.atomic_add(gw_ptr + kk * 4, tl.sum(gs * ((1.0 - a) * (1.0 - c)), axis=0))
            tl.atomic_add(gw_ptr + kk * 4 + 1, tl.sum(gs * ((1.0 - a) * c), axis=0))
            tl.atomic_add(gw_ptr + kk * 4 + 2, tl.sum(gs * (a * (1.0 - c)), axis=0))
            tl.atomic_add(gw_ptr + kk * 4 + 3, tl.sum(gs * (a * c), axis=0))
            if NEED_GX:
                ga = gs * ((w2 - w0) * (1.0 - c) + (w3 - w1) * c)
                gb = gs * ((w1 - w0) * (1.0 - a) + (w3 - w2) * a)
                xg = gx_ptr + b.to(tl.int64) * Nsrc
                tl.atomic_add(xg + la, ga, mask=ok)
                tl.atomic_add(xg + lb, gb, mask=ok)


# ----------------------------------------------------------------------------------
# Slot mixture at one position without a pool window (every dense slot layer). The input is
# read (inputs, batch), so the batch of one input is contiguous in memory for the leaf loads
# and for the input-gradient atomics; the (batch, inputs) x and grad_x are transposed outside
# the kernels. The atomics are relaxed: the sums are read only after the kernel has returned.
# ----------------------------------------------------------------------------------

@triton.jit
def _slot_dense_fwd_kernel(x_ptr, leaf_ptr, w_ptr, pr_ptr, y_ptr, B, N,
                           K: tl.constexpr, BINARY: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    b = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = b < B
    mix = tl.zeros([BLOCK], dtype=tl.float32)
    for s in tl.static_range(K):
        kk = s * N + n
        a = tl.load(x_ptr + tl.load(leaf_ptr + kk * 2).to(tl.int64) * B + b, mask=valid, other=0)
        c = tl.load(x_ptr + tl.load(leaf_ptr + kk * 2 + 1).to(tl.int64) * B + b, mask=valid, other=0)
        if not BINARY:
            a = a.to(tl.float32)
            c = c.to(tl.float32)
        y = _slot_value(a, c, tl.load(w_ptr + kk * 4), tl.load(w_ptr + kk * 4 + 1),
                        tl.load(w_ptr + kk * 4 + 2), tl.load(w_ptr + kk * 4 + 3), BINARY)
        mix = mix + tl.load(pr_ptr + kk) * y
    tl.store(y_ptr + b.to(tl.int64) * N + n, mix, mask=valid)


@triton.jit
def _slot_dense_bwd_kernel(gy_ptr, x_ptr, leaf_ptr, w_ptr, pr_ptr, gx_ptr, gw_ptr, gp_ptr, B, N,
                           K: tl.constexpr, BINARY: tl.constexpr, NEED_GX: tl.constexpr,
                           BLOCK: tl.constexpr):
    n = tl.program_id(0)
    b = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = b < B
    g = tl.load(gy_ptr + b.to(tl.int64) * N + n, mask=valid, other=0.0).to(tl.float32)
    for s in tl.static_range(K):
        kk = s * N + n
        la = tl.load(leaf_ptr + kk * 2).to(tl.int64) * B + b
        lb = tl.load(leaf_ptr + kk * 2 + 1).to(tl.int64) * B + b
        a = tl.load(x_ptr + la, mask=valid, other=0)
        c = tl.load(x_ptr + lb, mask=valid, other=0)
        if not BINARY:
            a = a.to(tl.float32)
            c = c.to(tl.float32)
        w0 = tl.load(w_ptr + kk * 4)
        w1 = tl.load(w_ptr + kk * 4 + 1)
        w2 = tl.load(w_ptr + kk * 4 + 2)
        w3 = tl.load(w_ptr + kk * 4 + 3)
        y = _slot_value(a, c, w0, w1, w2, w3, BINARY)
        gs = g * tl.load(pr_ptr + kk)
        zero = tl.zeros([BLOCK], dtype=tl.float32)
        tl.atomic_add(gp_ptr + kk, tl.sum(g * y, axis=0), sem="relaxed")
        if BINARY:
            pa = a != 0
            pb = c != 0
            na = a == 0
            nb = c == 0
            tl.atomic_add(gw_ptr + kk * 4, tl.sum(tl.where(na & nb, gs, zero), axis=0), sem="relaxed")
            tl.atomic_add(gw_ptr + kk * 4 + 1, tl.sum(tl.where(na & pb, gs, zero), axis=0), sem="relaxed")
            tl.atomic_add(gw_ptr + kk * 4 + 2, tl.sum(tl.where(pa & nb, gs, zero), axis=0), sem="relaxed")
            tl.atomic_add(gw_ptr + kk * 4 + 3, tl.sum(tl.where(pa & pb, gs, zero), axis=0), sem="relaxed")
        else:
            tl.atomic_add(gw_ptr + kk * 4, tl.sum(gs * ((1.0 - a) * (1.0 - c)), axis=0), sem="relaxed")
            tl.atomic_add(gw_ptr + kk * 4 + 1, tl.sum(gs * ((1.0 - a) * c), axis=0), sem="relaxed")
            tl.atomic_add(gw_ptr + kk * 4 + 2, tl.sum(gs * (a * (1.0 - c)), axis=0), sem="relaxed")
            tl.atomic_add(gw_ptr + kk * 4 + 3, tl.sum(gs * (a * c), axis=0), sem="relaxed")
            if NEED_GX:
                ga = gs * ((w2 - w0) * (1.0 - c) + (w3 - w1) * c)
                gb = gs * ((w1 - w0) * (1.0 - a) + (w3 - w2) * a)
                tl.atomic_add(gx_ptr + la, ga, mask=valid, sem="relaxed")
                tl.atomic_add(gx_ptr + lb, gb, mask=valid, sem="relaxed")


def _one_position(leaf, pos) -> bool:
    """True for a slot mixture with one position and no pool window (every dense layer): the dense kernels."""
    return leaf.shape[1] == 1 and pos.numel() == 1


def _slot_dense_fwd(x, leaf, w, pr, binary):
    """`slot_fwd` at one position: y (B, N, 1) and the empty window slot."""
    b = x.shape[0]
    k, n = pr.shape
    y = torch.empty(b, n, 1, dtype=torch.float32, device=x.device)
    _slot_dense_fwd_kernel[_grid(n, b, 128)](x.t().contiguous(), leaf, w, pr, y, b, n,
                                             K=k, BINARY=binary, BLOCK=128, enable_fp_fusion=False)
    return y, torch.empty(0, dtype=torch.uint8, device=x.device)


def _slot_dense_bwd(gy, x, leaf, w, pr, binary, need_gx):
    """`slot_bwd` at one position: (grad_x (B, Nsrc) or empty, grad_w, grad_pr)."""
    b, nsrc = x.shape
    k, n = pr.shape
    gw = torch.zeros_like(w, dtype=torch.float32)
    gp = torch.zeros(k, n, dtype=torch.float32, device=x.device)
    need_gx = bool(need_gx and not binary)
    gx = torch.zeros(nsrc, b, dtype=torch.float32, device=x.device) if need_gx else \
        torch.empty(0, dtype=torch.float32, device=x.device)
    _slot_dense_bwd_kernel[_grid(n, b, 128)](gy.contiguous(), x.t().contiguous(), leaf, w, pr, gx, gw, gp, b, n,
                                             K=k, BINARY=binary, NEED_GX=need_gx, BLOCK=128,
                                             enable_fp_fusion=False)
    return (gx.t().contiguous() if need_gx else gx), gw, gp


def slot_fwd(x, leaf, pos, w, pr, binary, need_arg):
    """`_slot_dense_fwd` for one position without a window, else `_slot_windowed_fwd`."""
    if _one_position(leaf, pos):
        return _slot_dense_fwd(x, leaf, w, pr, binary)
    return _slot_windowed_fwd(x, leaf, pos, w, pr, binary, need_arg)


def slot_bwd(gy, x, leaf, pos, arg, w, pr, binary, need_gx):
    """`_slot_dense_bwd` for one position without a window, else `_slot_windowed_bwd`."""
    if _one_position(leaf, pos):
        return _slot_dense_bwd(gy, x, leaf, w, pr, binary, need_gx)
    return _slot_windowed_bwd(gy, x, leaf, pos, arg, w, pr, binary, need_gx)


def _slot_windowed_fwd(x, leaf, pos, w, pr, binary, need_arg):
    """x (B, Nsrc); leaf (K*N, P, 2, 1) slot-major; pos (Q, WIN); w (K*N*4); pr (K, N) fp32."""
    b, nsrc = x.shape
    k, n = pr.shape
    p = leaf.shape[1]
    q, win = pos.shape
    y = torch.empty(b, n, q, dtype=torch.float32, device=x.device)
    store_arg = bool(need_arg and win > 1)
    arg = torch.empty(b, n, q, dtype=torch.uint8, device=x.device) if store_arg else \
        torch.empty(0, dtype=torch.uint8, device=x.device)
    grid = _grid(n, b * q, 128)
    _slot_fwd_kernel[grid](x, leaf, pos, w, pr, y, arg, b, n, p, q, nsrc,
                           K=k, WIN=win, BINARY=binary, STORE_ARG=store_arg, BLOCK=128,
                           enable_fp_fusion=False)
    return y, arg


def _slot_windowed_bwd(gy, x, leaf, pos, arg, w, pr, binary, need_gx):
    """Gradients of `_slot_windowed_fwd`: (grad_x (B, Nsrc) or empty, grad_w, grad_pr)."""
    b, nsrc = x.shape
    k, n = pr.shape
    p = leaf.shape[1]
    q, win = pos.shape
    gw = torch.zeros_like(w, dtype=torch.float32)
    gp = torch.zeros(k, n, dtype=torch.float32, device=x.device)
    need_gx = bool(need_gx and not binary)
    gx = torch.zeros(b, nsrc, dtype=torch.float32, device=x.device) if need_gx else \
        torch.empty(0, dtype=torch.float32, device=x.device)
    grid = _grid(n, b * q, 128)
    _slot_bwd_kernel[grid](gy.contiguous(), x, leaf, pos, arg, w, pr, gx, gw, gp, b, n, p, q, nsrc,
                           K=k, WIN=win, BINARY=binary, NEED_GX=need_gx, BLOCK=128,
                           enable_fp_fusion=False)
    return gx, gw, gp


@triton.jit
def _fold_bits_kernel(x_ptr, leaf_ptr, leaf_t_ptr, thr_ptr, out_ptr, K, P, Nsrc, tstride,
                      S0: tl.constexpr, BLOCK: tl.constexpr):
    k = tl.program_id(0)
    b = tl.program_id(1)
    p = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    ok = p < P
    bv = tl.zeros([BLOCK], dtype=tl.int32) + b
    a, c, la, lb = _load_leaves(x_ptr, leaf_ptr, leaf_t_ptr, thr_ptr, tstride, bv, k, p, ok,
                                P, Nsrc, S0, True, True)
    f = tl.arange(0, S0)
    o = (((b.to(tl.int64) * K + k) * P + p) * 2 * S0)[:, None] + f[None, :]
    tl.store(out_ptr + o, a, mask=ok[:, None])
    tl.store(out_ptr + o + S0, c, mask=ok[:, None])


def fold_leaf_bits(x, leaf_r, leaf_t, thr, tstride):
    """Debug output of the fold (G4): the in-kernel leaf bits, uint8 (B, K, P, 2, S0)."""
    b, nsrc = x.shape
    k, p, _, s0 = leaf_r.shape
    out = torch.empty(b, k, p, 2, s0, dtype=torch.uint8, device=x.device)
    block = 64
    _fold_bits_kernel[(k, b, triton.cdiv(p, block))](
        x, leaf_r, leaf_t, thr, out, k, p, nsrc, tstride, S0=s0, BLOCK=block)
    return out
