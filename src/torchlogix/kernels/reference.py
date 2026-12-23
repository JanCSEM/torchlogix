"""Pure-PyTorch statement of the fused-tree algorithm (CPU tests, and the fallback the
`fused` backend uses where neither Triton nor CUDA is available, e.g. local pytest).

Same inputs and outputs as the Triton / CUDA kernels in `ops.py`:

    x      (B, Nsrc)       one row per sample (uint8 bits when `binary`, else fp32 / bf16)
    leaf   (K, P, 2, S)    int32 gather table, S = 2**(D-1)
    pos    (Q, WIN)        int32 window table over the P positions (-1 = none)
    w      (sum_l S_l*K*4) concatenated sigma(W) / hard weights, level 0 first

and the output (B, K, Q) = max over the window of the tree root, plus the first-max
window slot (uint8, only for WIN > 1).
"""

import torch

from .plan import level_offsets


def lut(a, b, w0, w1, w2, w3):
    """Same operation order as weighted_light_basis_sum_2 (bitwise equal in fp32)."""
    return (((w0 * ((1 - a) * (1 - b)) + w1 * ((1 - a) * b)) + w2 * (a * (1 - b)))
            + w3 * (a * b))


def _level_w(w, depth, k, lvl, dtype):
    s0 = 1 << (depth - 1)
    offs, _ = level_offsets(depth, k)
    n = s0 >> lvl
    blk = w[offs[lvl]: offs[lvl] + n * k * 4].view(n, k, 4)       # (n, K, 4)
    return blk.permute(1, 0, 2)                                    # (K, n, 4)


def leaves_of(x, leaf, pos, fold=None):
    """(idx, leaves): the gather indices (K, Q, WIN, 2, S) and the leaf values
    (B, K, Q, WIN, 2, S) of every window position. With `fold = (leaf_t, thr, tstride)`
    `x` is the RAW input and `leaf` the raw-element table (-1 = padding): the leaf is the bit
    `x[raw] > thr[t]`, computed here (uint8), exactly the compare the materialised
    thermometer does. `thr` is the flat threshold buffer; `tstride` > 0 means one threshold
    row of that length per sample."""
    posc = pos.long().clamp(min=0)
    idx = leaf.long()[:, posc]
    if fold is None:
        return idx, x[:, idx]
    leaf_t, thr, tstride = fold
    it = leaf_t.long()[:, posc]
    xv = x[:, idx.clamp(min=0)]
    tv = thr.view(x.shape[0], -1)[:, it] if tstride else thr[it]
    return idx, ((xv > tv) & (idx >= 0)).to(torch.uint8)


def tree_roots(x, leaf, pos, w, depth, binary, fold=None):
    """(B, K, Q, WIN) roots (garbage where pos < 0), differentiable in x and w."""
    k, p, _, s0 = leaf.shape
    q, win = pos.shape
    idx, leaves = leaves_of(x, leaf, pos, fold)                    # (B, K, Q, WIN, 2, S)
    a, b = leaves[..., 0, :], leaves[..., 1, :]
    w0 = _level_w(w, depth, k, 0, None)[None, :, None, None]       # (1, K, 1, 1, S, 4)
    if binary:
        ab, bb = a.bool(), b.bool()
        out = torch.where(ab, torch.where(bb, w0[..., 3], w0[..., 2]),
                          torch.where(bb, w0[..., 1], w0[..., 0]))
    else:
        a, b = a.float(), b.float()
        out = lut(a, b, w0[..., 0], w0[..., 1], w0[..., 2], w0[..., 3])
    for lvl in range(1, depth):
        wl = _level_w(w, depth, k, lvl, None)[None, :, None, None]
        v = out.unflatten(-1, (out.shape[-1] // 2, 2))
        out = lut(v[..., 0], v[..., 1], wl[..., 0], wl[..., 1], wl[..., 2], wl[..., 3])
    return out[..., 0]


def forward(x, leaf, pos, w, depth, binary, out_dtype, fold=None, andmask=None):
    """`andmask` (K,) bool: the channels whose window reduction is the minimum (AND) instead of the maximum (OR); the
    first-max slot returned is that of the maximum either way, so it is only meaningful without a mask."""
    roots = tree_roots(x, leaf, pos, w, depth, binary, fold)       # (B, K, Q, WIN)
    q, win = pos.shape
    if win == 1:
        return roots[..., 0].to(out_dtype), roots.new_zeros(0, dtype=torch.uint8)
    valid = (pos >= 0)[None, None]
    hi = torch.where(valid, roots, torch.full_like(roots, float("-inf")))
    y, arg = hi.max(dim=-1)                                        # first max on ties
    if andmask is not None:
        lo = torch.where(valid, roots, torch.full_like(roots, float("inf"))).min(dim=-1).values
        y = torch.where(andmask[None, :, None], lo, y)
    return y.to(out_dtype), arg.to(torch.uint8)


def _levels(x, leaf, pos, w, depth, binary, fold=None):
    """Leaves and the output of every tree level: (idx, a0, b0, [out_0 .. out_{D-1}])."""
    k = leaf.shape[0]
    idx, leaves = leaves_of(x, leaf, pos, fold)
    a, b = leaves[..., 0, :], leaves[..., 1, :]
    w0 = _level_w(w, depth, k, 0, None)[None, :, None, None]
    if binary:
        ab, bb = a.bool(), b.bool()
        out = torch.where(ab, torch.where(bb, w0[..., 3], w0[..., 2]),
                          torch.where(bb, w0[..., 1], w0[..., 0]))
    else:
        a, b = a.float(), b.float()
        out = lut(a, b, w0[..., 0], w0[..., 1], w0[..., 2], w0[..., 3])
    outs = [out]
    for lvl in range(1, depth):
        wl = _level_w(w, depth, k, lvl, None)[None, :, None, None]
        v = out.unflatten(-1, (out.shape[-1] // 2, 2))
        out = lut(v[..., 0], v[..., 1], wl[..., 0], wl[..., 1], wl[..., 2], wl[..., 3])
        outs.append(out)
    return idx, a, b, outs


def backward(gy, x, leaf, pos, w, depth, binary, need_gx, fold=None, want_gin=False):
    """Hand-written backward with the kernels' algorithm: arg-max window slot only,
    interior recomputed, grad_W summed over samples / positions, grad_x scatter-added.
    Returns (gx (B, Nsrc) fp32 or None, gw like w). Runs without autograd (custom-op
    bodies cannot differentiate); tests check it against autograd of `forward`.

    With `want_gin` it returns (gx, gw, gin) where gin (B, 2, K, P, S) is the gradient of the loss with respect to
    the two inputs of every level-0 gate at every window position (zero except at the arg-max position of each
    output), the quantity the gathered-input tensor of the unfused forward would receive."""
    bsz, nsrc = x.shape
    k = leaf.shape[0]
    q, win = pos.shape
    idx, a0, b0, outs = _levels(x, leaf, pos, w, depth, binary, fold)
    roots = outs[-1][..., 0]                                       # (B, K, Q, WIN)
    valid = (pos >= 0)[None, None]
    roots = torch.where(valid, roots, torch.full_like(roots, float("-inf")))
    sel = roots.argmax(-1) if win > 1 else torch.zeros(roots.shape[:-1], dtype=torch.long)
    onehot = torch.nn.functional.one_hot(sel, win).to(torch.float32)        # (B, K, Q, WIN)
    g = (onehot * gy.float().unsqueeze(-1)).unsqueeze(-1)                   # (B,K,Q,WIN,1)
    offs, total = level_offsets(depth, k)
    gw = torch.zeros(total, dtype=torch.float32)
    gx = torch.zeros(bsz, nsrc, dtype=torch.float32) if need_gx and not binary else None
    gin = torch.zeros(bsz, 2, k, leaf.shape[1], 1 << (depth - 1), dtype=torch.float32) if want_gin else None
    for lvl in range(depth - 1, -1, -1):
        n = (1 << (depth - 1)) >> lvl
        wl = _level_w(w, depth, k, lvl, None)[None, :, None, None]          # (1,K,1,1,n,4)
        if lvl == 0:
            a, b = a0, b0
        else:
            v = outs[lvl - 1].unflatten(-1, (n, 2))
            a, b = v[..., 0], v[..., 1]
        if binary and lvl == 0:
            ab, bb = a.bool(), b.bool()
            bas = [(~ab & ~bb), (~ab & bb), (ab & ~bb), (ab & bb)]
            bas = [m.to(torch.float32) for m in bas]
        else:
            bas = [(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b]
        blk = torch.stack([(g * bs).sum(dim=(0, 2, 3)) for bs in bas], dim=-1)   # (K, n, 4)
        gw[offs[lvl]: offs[lvl] + n * k * 4] = blk.permute(1, 0, 2).reshape(-1)
        if binary and lvl == 0 and not want_gin:
            continue
        w0, w1, w2, w3 = (wl[..., e] for e in range(4))
        af, bf = (a.float(), b.float()) if binary and lvl == 0 else (a, b)
        ga = g * ((w2 - w0) * (1 - bf) + (w3 - w1) * bf)
        gb = g * ((w1 - w0) * (1 - af) + (w3 - w2) * af)
        if lvl == 0 and want_gin:
            pv = pos.reshape(-1)
            keep = pv >= 0
            for j, gg in enumerate((ga, gb)):
                src = gg.reshape(bsz, k, q * win, -1)[:, :, keep]
                gin[:, j].index_add_(2, pv[keep].long(), src)
            if binary or gx is None:
                continue
        if lvl > 0:
            g = torch.stack([ga, gb], dim=-1).flatten(-2)
        elif gx is not None:
            ia, ib = idx[..., 0, :], idx[..., 1, :]                          # (K,Q,WIN,S)
            for gg, ii in ((ga, ia), (gb, ib)):
                gx.index_add_(1, ii.reshape(-1), gg.reshape(bsz, -1))
    return (gx, gw, gin) if want_gin else (gx, gw)


def backward_autograd(gy, x, leaf, pos, w, depth, binary, need_gx, fold=None):
    """Autograd of `forward`: the independent check of `backward` and of the kernels."""
    with torch.enable_grad():
        xx = x.detach().float().requires_grad_(need_gx and not binary)
        ww = w.detach().clone().requires_grad_(True)
        y, _ = forward(xx if not binary else x, leaf, pos, ww, depth, binary, torch.float32,
                       fold)
        ins = [ww] + ([xx] if need_gx and not binary else [])
        g = torch.autograd.grad(y, ins, gy.float())
    return (g[1] if len(g) > 1 else None), g[0]


def slot_mixture(x, leaf, pos, w, pr, binary):
    """Probability-weighted slot gates at every window position, (B, N, Q, WIN); garbage where pos < 0.

    x (B, Nsrc); leaf (K*N, P, 2, 1) slot-major (slot s of channel n is row s*N + n); pos (Q, WIN);
    w (K*N*4) the slot LUT tables; pr (K, N) slot probabilities. The K slot gates are summed in slot order.
    """
    k, n = pr.shape
    posc = pos.long().clamp(min=0)
    idx = leaf.long()[:, posc, :, 0]                                  # (K*N, Q, WIN, 2)
    leaves = x[:, idx]                                                # (B, K*N, Q, WIN, 2)
    a, b = leaves[..., 0], leaves[..., 1]
    wk = w.view(k * n, 4)[None, :, None, None]
    if binary:
        ab, bb = a.bool(), b.bool()
        g = torch.where(ab, torch.where(bb, wk[..., 3], wk[..., 2]), torch.where(bb, wk[..., 1], wk[..., 0]))
    else:
        g = lut(a.float(), b.float(), wk[..., 0], wk[..., 1], wk[..., 2], wk[..., 3])
    g = g.view(x.shape[0], k, n, *g.shape[2:])                        # (B, K, N, Q, WIN)
    mix = pr[0][None, :, None, None] * g[:, 0]
    for s in range(1, k):
        mix = mix + pr[s][None, :, None, None] * g[:, s]
    return mix


def slot_forward(x, leaf, pos, w, pr, binary):
    """Slot mixture, (B, N, Q) and the first-max window slot (B, N, Q) uint8 (empty for WIN = 1).

    Per window position the K slot gates are summed in slot order with their probabilities (`slot_mixture`), then the
    max over the window is taken on that mixture.
    """
    mix = slot_mixture(x, leaf, pos, w, pr, binary)
    q, win = pos.shape
    if win == 1:
        return mix[..., 0], mix.new_zeros(0, dtype=torch.uint8)
    mix = torch.where((pos >= 0)[None, None], mix, torch.full_like(mix, float("-inf")))
    y, arg = mix.max(dim=-1)
    return y, arg.to(torch.uint8)


def slot_backward(gy, x, leaf, pos, w, pr, binary, need_gx):
    """(gx or None, gw, gp) of `slot_forward` with the kernels' algorithm: only the first-max window position of
    each output gets gradient, the K slot gates are recomputed there, grad_w and grad_pr are summed over samples
    and positions and grad_x is scatter-added. Runs without autograd (custom-op bodies cannot differentiate)."""
    q, win = pos.shape
    _, arg = slot_forward(x, leaf, pos, w, pr, binary)
    sel = arg.long() if win > 1 else torch.zeros(x.shape[0], pr.shape[1], q, dtype=torch.long)
    p = pos.long()[torch.arange(q)[None, None, :], sel]                         # (B, N, Q) position of each output
    ok = (p >= 0).float()
    return _slot_grads(gy.float() * ok, p.clamp(min=0), x, leaf, w, pr, binary, need_gx)[:3]


def _slot_grads(g, p, x, leaf, w, pr, binary, need_gx):
    """(gx or None, gw, gp, mix) of the K slot gates recomputed at positions `p` (B, N, Q) with upstream gradient `g`
    (B, N, Q); `mix` (B, N, Q) is the probability-weighted slot sum there."""
    k, n = pr.shape
    bsz, nsrc = x.shape
    leaf4 = leaf.long().view(k, n, leaf.shape[1], 2)
    nidx = torch.arange(n)[None, :, None]
    rows = torch.arange(bsz)[:, None, None]
    w4 = w.view(k, n, 4)
    gw = torch.zeros(k, n, 4, dtype=torch.float32)
    gp = torch.zeros(k, n, dtype=torch.float32)
    gx = torch.zeros(bsz, nsrc, dtype=torch.float32) if need_gx and not binary else None
    mix = torch.zeros(g.shape, dtype=torch.float32)
    for s in range(k):
        ia, ib = leaf4[s][nidx, p, 0], leaf4[s][nidx, p, 1]                      # (B, N, Q)
        a, b = x[rows, ia], x[rows, ib]
        w0, w1, w2, w3 = (w4[s, :, e][None, :, None] for e in range(4))
        if binary:
            ab, bb = a.bool(), b.bool()
            bas = [(~ab & ~bb), (~ab & bb), (ab & ~bb), (ab & bb)]
            bas = [m.to(torch.float32) for m in bas]
            y = torch.where(ab, torch.where(bb, w3, w2), torch.where(bb, w1, w0))
        else:
            a, b = a.float(), b.float()
            bas = [(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b]
            y = lut(a, b, w0, w1, w2, w3)
        mix = mix + pr[s][None, :, None] * y
        gs = g * pr[s][None, :, None]
        gp[s] = (g * y).sum(dim=(0, 2))
        gw[s] = torch.stack([(gs * m).sum(dim=(0, 2)) for m in bas], dim=-1)
        if gx is not None:
            ga = gs * ((w2 - w0) * (1 - b) + (w3 - w1) * b)
            gb = gs * ((w1 - w0) * (1 - a) + (w3 - w2) * a)
            for gg, ii in ((ga, ia), (gb, ib)):
                gx.view(-1).index_add_(0, (rows * nsrc + ii).reshape(-1), gg.reshape(-1))
    return gx, gw.reshape(-1), gp, mix


def slot_forward_pool(x, leaf, pos, w, pr, s, binary):
    """Slot mixture with a learned window pool: (B, N, Q) = s * window max + (1 - s) * window min of the mixture, and
    the first-max and first-min window slots (2, B, N, Q) uint8 (empty for WIN = 1).

    s: (N,) weight of the maximum per channel
    The other arguments are those of `slot_forward`.
    """
    k, n = pr.shape
    q, win = pos.shape
    mix = slot_mixture(x, leaf, pos, w, pr, binary)
    sw = s[None, :, None]
    if win == 1:
        m = mix[..., 0]
        return sw * m + (1 - sw) * m, mix.new_zeros(0, dtype=torch.uint8)
    valid = (pos >= 0)[None, None]
    hi, ahi = torch.where(valid, mix, torch.full_like(mix, float("-inf"))).max(dim=-1)
    lo, alo = torch.where(valid, mix, torch.full_like(mix, float("inf"))).min(dim=-1)
    return sw * hi + (1 - sw) * lo, torch.stack([ahi, alo]).to(torch.uint8)


def slot_backward_pool(gy, x, leaf, pos, w, pr, s, binary, need_gx):
    """(gx or None, gw, gp, gs) of `slot_forward_pool` with the kernels' algorithm: the maximum's position gets the
    gradient s * gy, the minimum's (1 - s) * gy, and gs = sum gy (max - min) per channel."""
    q, win = pos.shape
    bsz, n = x.shape[0], pr.shape[1]
    _, arg = slot_forward_pool(x, leaf, pos, w, pr, s, binary)
    sw = s[None, :, None]
    sel = arg.long() if win > 1 else torch.zeros(2, bsz, n, q, dtype=torch.long)
    parts, mixes = [], []
    for sel_j, scale in ((sel[0], sw), (sel[1], 1 - sw)):
        p = pos.long()[torch.arange(q)[None, None, :], sel_j]
        ok = (p >= 0).float()
        got = _slot_grads(gy.float() * ok * scale, p.clamp(min=0), x, leaf, w, pr, binary, need_gx)
        parts.append(got)
        mixes.append(got[3])
    ok_hi = (pos.long()[torch.arange(q)[None, None, :], sel[0]] >= 0).float()
    ok_lo = (pos.long()[torch.arange(q)[None, None, :], sel[1]] >= 0).float()
    gs = (gy.float() * (mixes[0] * ok_hi - mixes[1] * ok_lo)).sum(dim=(0, 2))
    gx = parts[0][0] if parts[0][0] is None else parts[0][0] + parts[1][0]
    return gx, parts[0][1] + parts[1][1], parts[0][2] + parts[1][2], gs
