"""The fused tree op: `torch.library` custom ops with autograd, so eager and
`torch.compile` (Inductor fuses the glue around them) see the same op.

    tree_fwd(x, leaf, pos, w, depth, binary, out_bf16, need_arg) -> (y, arg)
    tree_bwd(gy, x, leaf, pos, arg, w, depth, binary, need_gx)   -> (gx, gw)

Implementation choice per call: CUDA tensors -> Triton (`FUSED_LANG` "triton" | "auto"; the
CUDA C++ candidate lost the H027 bake-off and was removed); CPU tensors -> `CPU_IMPL`
("reference" = pure PyTorch, "triton" = the Triton CPU interpreter, TRITON_INTERPRET=1).
"""

import os
from typing import Optional, Tuple

import torch

from . import reference

FUSED_LANG = os.environ.get("TORCHLOGIX_FUSED_LANG", "auto")
CPU_IMPL = "reference"


def triton_available() -> bool:
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


def resolve_lang(device_type: str) -> str:
    """The implementation a call on `device_type` uses. Triton is the only GPU kernel
    language; it raises when it cannot be imported (no silent fallback). The pick is
    recorded by the callers (`LutState.lang`)."""
    if device_type == "cuda":
        if FUSED_LANG not in ("auto", "triton"):
            raise ValueError(f"FUSED_LANG / TORCHLOGIX_FUSED_LANG must be auto|triton, "
                             f"got {FUSED_LANG!r}")
        if not triton_available():
            raise RuntimeError("the fused backend on CUDA needs triton, which is not importable")
        return "triton"
    return CPU_IMPL


def _impl(lang):
    if lang == "triton":
        from . import triton_tree
        return triton_tree
    return None


@torch.library.custom_op("torchlogix::tree_fwd", mutates_args=())
def tree_fwd(x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor, w: torch.Tensor,
             depth: int, binary: bool, out_bf16: bool, need_arg: bool
             ) -> Tuple[torch.Tensor, torch.Tensor]:
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    impl = _impl(resolve_lang(x.device.type))
    if impl is None:
        y, arg = reference.forward(x, leaf, pos, w, depth, binary, out_dtype)
        if not need_arg or pos.shape[1] == 1:
            arg = arg.new_empty(0)
        return y.contiguous(), arg.contiguous()
    return impl.fwd(x, leaf, pos, w, depth, binary, out_dtype, need_arg)


@tree_fwd.register_fake
def _(x, leaf, pos, w, depth, binary, out_bf16, need_arg):
    b, k, (q, win) = x.shape[0], leaf.shape[0], pos.shape
    y = x.new_empty((b, k, q), dtype=torch.bfloat16 if out_bf16 else torch.float32)
    arg = x.new_empty((b, k, q) if (need_arg and win > 1) else (0,), dtype=torch.uint8)
    return y, arg


@torch.library.custom_op("torchlogix::tree_bwd", mutates_args=())
def tree_bwd(gy: torch.Tensor, x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor,
             arg: torch.Tensor, w: torch.Tensor, depth: int, binary: bool, need_gx: bool
             ) -> Tuple[torch.Tensor, torch.Tensor]:
    need_gx = bool(need_gx and not binary)
    impl = _impl(resolve_lang(x.device.type))
    if impl is None:
        gx, gw = reference.backward(gy, x, leaf, pos, w, depth, binary, need_gx)
    else:
        gx, gw = impl.bwd(gy, x, leaf, pos, arg, w, depth, binary, need_gx)
    if gx is None:
        gx = gw.new_empty(0)
    return gx, gw


@tree_bwd.register_fake
def _(gy, x, leaf, pos, arg, w, depth, binary, need_gx):
    gx = x.new_empty(x.shape if (need_gx and not binary) else (0,), dtype=torch.float32)
    return gx, torch.empty_like(w)


def _setup(ctx, inputs, output):
    x, leaf, pos, w, depth, binary, out_bf16, need_arg = inputs
    _, arg = output
    ctx.save_for_backward(x, leaf, pos, arg, w)
    ctx.depth, ctx.binary = depth, binary


def _backward(ctx, gy, _garg):
    x, leaf, pos, arg, w = ctx.saved_tensors
    need_gx = bool(ctx.needs_input_grad[0])
    gx, gw = tree_bwd(gy, x, leaf, pos, arg, w, ctx.depth, ctx.binary, need_gx)
    gx = gx.to(x.dtype) if need_gx else None
    return gx, None, None, gw, None, None, None, None


tree_fwd.register_autograd(_backward, setup_context=_setup)


def tree(x: torch.Tensor, leaf, pos, w, depth: int, binary: bool, out_bf16: bool) -> torch.Tensor:
    """Run the fused tree op; returns y (B, K, Q)."""
    need_arg = bool(torch.is_grad_enabled() and (w.requires_grad or x.requires_grad))
    y, _ = tree_fwd(x, leaf, pos, w, depth, binary, out_bf16, need_arg)
    return y


# ----------------------------------------------------------------------------------
# Gate-input gradient: the same fused tree, with a probe input whose gradient is the gradient of the loss with
# respect to the two inputs of every level-0 gate at every window position, shape (B, 2, K, P, S0): what the
# gathered-input tensor of the unfused forward would receive, written without that tensor's forward. The probe
# does not enter the forward; its values are never read, so a stride-0 view of one zero is enough. An `x` that
# requires grad also receives its gradient, the one `tree_fwd` gives it (the same kernel call).
#
#   tree_probe_fwd(x, leaf, pos, w, probe, depth, binary, out_bf16, need_arg) -> (y, arg)
#   tree_probe_bwd(gy, x, leaf, pos, arg, w, depth, binary, need_gx)           -> (gx, gw, gin)
# ----------------------------------------------------------------------------------

@torch.library.custom_op("torchlogix::tree_probe_fwd", mutates_args=())
def tree_probe_fwd(x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor, w: torch.Tensor,
                   probe: torch.Tensor, depth: int, binary: bool, out_bf16: bool, need_arg: bool
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    return tree_fwd(x, leaf, pos, w, depth, binary, out_bf16, need_arg)


@tree_probe_fwd.register_fake
def _(x, leaf, pos, w, probe, depth, binary, out_bf16, need_arg):
    b, k, (q, win) = x.shape[0], leaf.shape[0], pos.shape
    y = x.new_empty((b, k, q), dtype=torch.bfloat16 if out_bf16 else torch.float32)
    arg = x.new_empty((b, k, q) if (need_arg and win > 1) else (0,), dtype=torch.uint8)
    return y, arg


@torch.library.custom_op("torchlogix::tree_probe_bwd", mutates_args=())
def tree_probe_bwd(gy: torch.Tensor, x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor,
                   arg: torch.Tensor, w: torch.Tensor, depth: int, binary: bool, need_gx: bool
                   ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    need_gx = bool(need_gx and not binary)
    impl = _impl(resolve_lang(x.device.type))
    if impl is None:
        gx, gw, gin = reference.backward(gy, x, leaf, pos, w, depth, binary, need_gx, want_gin=True)
    else:
        gx, gw, gin = impl.bwd(gy, x, leaf, pos, arg, w, depth, binary, need_gx, want_gin=True)
    if gx is None:
        gx = gw.new_empty(0)
    return gx, gw, gin


@tree_probe_bwd.register_fake
def _(gy, x, leaf, pos, arg, w, depth, binary, need_gx):
    k, p = leaf.shape[0], leaf.shape[1]
    gx = x.new_empty(x.shape if (need_gx and not binary) else (0,), dtype=torch.float32)
    return gx, torch.empty_like(w), x.new_empty((x.shape[0], 2, k, p, 1 << (depth - 1)), dtype=torch.float32)


def _probe_setup(ctx, inputs, output):
    x, leaf, pos, w, probe, depth, binary, out_bf16, need_arg = inputs
    _, arg = output
    ctx.save_for_backward(x, leaf, pos, arg, w)
    ctx.depth, ctx.binary = depth, binary


def _probe_backward(ctx, gy, _garg):
    x, leaf, pos, arg, w = ctx.saved_tensors
    need_gx = bool(ctx.needs_input_grad[0])
    gx, gw, gin = tree_probe_bwd(gy, x, leaf, pos, arg, w, ctx.depth, ctx.binary, need_gx)
    gx = gx.to(x.dtype) if need_gx else None
    return gx, None, None, gw, gin, None, None, None, None


tree_probe_fwd.register_autograd(_probe_backward, setup_context=_probe_setup)


def tree_probe(x: torch.Tensor, leaf, pos, w, probe, depth: int, binary: bool, out_bf16: bool) -> torch.Tensor:
    """Run the fused tree op with a gate-input probe; returns y (B, K, Q).

    The probe's gradient is the gradient of the gate inputs; an `x` that requires grad gets its own gradient as well.
    """
    y, _ = tree_probe_fwd(x, leaf, pos, w, probe, depth, binary, out_bf16, True)
    return y


# ----------------------------------------------------------------------------------
# H030 fold: the first logic layer reads the RAW fp32 input and computes its leaf bits
# (x[raw] > thr[t]) inside the tree kernel; no thermometer tensor is materialised.
#
#   tree_fold_fwd(x, leaf_r, leaf_t, thr, tstride, pos, w, depth, out_bf16, need_arg) -> (y, arg)
#   tree_fold_bwd(gy, x, leaf_r, leaf_t, thr, tstride, pos, arg, w, depth)            -> gw
#
# Only grad_W exists (the leaves are comparisons: no gradient reaches x, exactly as with
# the materialised thermometer). Same implementation choice as `tree_fwd`.
# ----------------------------------------------------------------------------------

@torch.library.custom_op("torchlogix::tree_fold_fwd", mutates_args=())
def tree_fold_fwd(x: torch.Tensor, leaf_r: torch.Tensor, leaf_t: torch.Tensor, thr: torch.Tensor,
                  tstride: int, pos: torch.Tensor, w: torch.Tensor, depth: int, out_bf16: bool,
                  need_arg: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    impl = _impl(resolve_lang(x.device.type))
    fold = (leaf_t, thr, tstride)
    if impl is None:
        y, arg = reference.forward(x, leaf_r, pos, w, depth, True, out_dtype, fold)
        if not need_arg or pos.shape[1] == 1:
            arg = arg.new_empty(0)
        return y.contiguous(), arg.contiguous()
    return impl.fwd(x, leaf_r, pos, w, depth, True, out_dtype, need_arg, fold)


@tree_fold_fwd.register_fake
def _(x, leaf_r, leaf_t, thr, tstride, pos, w, depth, out_bf16, need_arg):
    b, k, (q, win) = x.shape[0], leaf_r.shape[0], pos.shape
    y = x.new_empty((b, k, q), dtype=torch.bfloat16 if out_bf16 else torch.float32)
    arg = x.new_empty((b, k, q) if (need_arg and win > 1) else (0,), dtype=torch.uint8)
    return y, arg


@torch.library.custom_op("torchlogix::tree_fold_bwd", mutates_args=())
def tree_fold_bwd(gy: torch.Tensor, x: torch.Tensor, leaf_r: torch.Tensor, leaf_t: torch.Tensor,
                  thr: torch.Tensor, tstride: int, pos: torch.Tensor, arg: torch.Tensor,
                  w: torch.Tensor, depth: int) -> torch.Tensor:
    impl = _impl(resolve_lang(x.device.type))
    fold = (leaf_t, thr, tstride)
    if impl is None:
        _, gw = reference.backward(gy, x, leaf_r, pos, w, depth, True, False, fold)
    else:
        _, gw = impl.bwd(gy, x, leaf_r, pos, arg, w, depth, True, False, fold)
    return gw


@tree_fold_bwd.register_fake
def _(gy, x, leaf_r, leaf_t, thr, tstride, pos, arg, w, depth):
    return torch.empty_like(w)


def _fold_setup(ctx, inputs, output):
    x, leaf_r, leaf_t, thr, tstride, pos, w, depth, out_bf16, need_arg = inputs
    _, arg = output
    ctx.save_for_backward(x, leaf_r, leaf_t, thr, pos, arg, w)
    ctx.depth, ctx.tstride = depth, tstride


def _fold_backward(ctx, gy, _garg):
    x, leaf_r, leaf_t, thr, pos, arg, w = ctx.saved_tensors
    gw = tree_fold_bwd(gy, x, leaf_r, leaf_t, thr, ctx.tstride, pos, arg, w, ctx.depth)
    return None, None, None, None, None, None, gw, None, None, None


tree_fold_fwd.register_autograd(_fold_backward, setup_context=_fold_setup)


def tree_fold(x, leaf_r, leaf_t, thr, tstride: int, pos, w, depth: int,
              out_bf16: bool) -> torch.Tensor:
    """Run the folded first-layer tree op; returns y (B, K, Q)."""
    need_arg = bool(torch.is_grad_enabled() and w.requires_grad)
    y, _ = tree_fold_fwd(x, leaf_r, leaf_t, thr, tstride, pos, w, depth, out_bf16, need_arg)
    return y


# ----------------------------------------------------------------------------------
# Slot mixture: K single-gate slots per output channel are evaluated, weighted by their
# probabilities and summed inside the kernel (no (B, K*N, Q) tensor); the window max of a
# fused pool is taken on the mixture. Backward recomputes the slot gates.
#
#   slot_fwd(x, leaf, pos, w, pr, binary, need_arg) -> (y, arg)
#   slot_bwd(gy, x, leaf, pos, arg, w, pr, binary, need_gx) -> (gx, gw, gp)
# ----------------------------------------------------------------------------------

@torch.library.custom_op("torchlogix::slot_fwd", mutates_args=())
def slot_fwd(x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor, w: torch.Tensor, pr: torch.Tensor,
             binary: bool, need_arg: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    impl = _impl(resolve_lang(x.device.type))
    if impl is None:
        y, arg = reference.slot_forward(x, leaf, pos, w, pr, binary)
        if not need_arg or pos.shape[1] == 1:
            arg = arg.new_empty(0)
        return y.contiguous(), arg.contiguous()
    return impl.slot_fwd(x, leaf, pos, w, pr, binary, need_arg)


@slot_fwd.register_fake
def _(x, leaf, pos, w, pr, binary, need_arg):
    b, (k, n), (q, win) = x.shape[0], pr.shape, pos.shape
    y = x.new_empty((b, n, q), dtype=torch.float32)
    arg = x.new_empty((b, n, q) if (need_arg and win > 1) else (0,), dtype=torch.uint8)
    return y, arg


@torch.library.custom_op("torchlogix::slot_bwd", mutates_args=())
def slot_bwd(gy: torch.Tensor, x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor, arg: torch.Tensor,
             w: torch.Tensor, pr: torch.Tensor, binary: bool, need_gx: bool
             ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    need_gx = bool(need_gx and not binary)
    impl = _impl(resolve_lang(x.device.type))
    if impl is None:
        gx, gw, gp = reference.slot_backward(gy, x, leaf, pos, w, pr, binary, need_gx)
    else:
        gx, gw, gp = impl.slot_bwd(gy, x, leaf, pos, arg, w, pr, binary, need_gx)
    if gx is None:
        gx = gw.new_empty(0)
    return gx, gw, gp


@slot_bwd.register_fake
def _(gy, x, leaf, pos, arg, w, pr, binary, need_gx):
    gx = x.new_empty(x.shape if (need_gx and not binary) else (0,), dtype=torch.float32)
    return gx, torch.empty_like(w), torch.empty_like(pr)


def _slot_setup(ctx, inputs, output):
    x, leaf, pos, w, pr, binary, need_arg = inputs
    _, arg = output
    ctx.save_for_backward(x, leaf, pos, arg, w, pr)
    ctx.binary = binary


def _slot_backward(ctx, gy, _garg):
    x, leaf, pos, arg, w, pr = ctx.saved_tensors
    need_gx = bool(ctx.needs_input_grad[0])
    gx, gw, gp = slot_bwd(gy, x, leaf, pos, arg, w, pr, ctx.binary, need_gx)
    gx = gx.to(x.dtype) if need_gx else None
    return gx, None, None, gw, gp, None, None


slot_fwd.register_autograd(_slot_backward, setup_context=_slot_setup)


def slot_mix(x: torch.Tensor, leaf, pos, w, pr, binary: bool) -> torch.Tensor:
    """Run the fused slot-mixture op; returns y (B, N, Q) for `pr` (K, N) and the K*N slot gates (slot-major)."""
    need_arg = bool(torch.is_grad_enabled() and (w.requires_grad or x.requires_grad or pr.requires_grad))
    y, _ = slot_fwd(x, leaf, pos, w, pr, binary, need_arg)
    return y


# ----------------------------------------------------------------------------------
# Slot mixture with a learned window pool: the pooled output is s * (window max) + (1 - s) * (window min) of the
# mixture, per channel weight s (N,). Backward: the maximum's position gets s * gy, the minimum's (1 - s) * gy,
# and gs = sum gy * (max - min).
#
#   slot_pool_fwd(x, leaf, pos, w, pr, s, binary, need_arg) -> (y, arg)         arg (2, B, N, Q): max slot, min slot
#   slot_pool_bwd(gy, x, leaf, pos, arg, w, pr, s, binary, need_gx) -> (gx, gw, gp, gs)
# ----------------------------------------------------------------------------------

@torch.library.custom_op("torchlogix::slot_pool_fwd", mutates_args=())
def slot_pool_fwd(x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor, w: torch.Tensor, pr: torch.Tensor,
                  s: torch.Tensor, binary: bool, need_arg: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    impl = _impl(resolve_lang(x.device.type))
    if impl is None:
        y, arg = reference.slot_forward_pool(x, leaf, pos, w, pr, s, binary)
        if not need_arg or pos.shape[1] == 1:
            arg = arg.new_empty(0)
        return y.contiguous(), arg.contiguous()
    return impl.slot_pool_fwd(x, leaf, pos, w, pr, s, binary, need_arg)


@slot_pool_fwd.register_fake
def _(x, leaf, pos, w, pr, s, binary, need_arg):
    b, (k, n), (q, win) = x.shape[0], pr.shape, pos.shape
    y = x.new_empty((b, n, q), dtype=torch.float32)
    arg = x.new_empty((2, b, n, q) if (need_arg and win > 1) else (0,), dtype=torch.uint8)
    return y, arg


@torch.library.custom_op("torchlogix::slot_pool_bwd", mutates_args=())
def slot_pool_bwd(gy: torch.Tensor, x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor, arg: torch.Tensor,
                  w: torch.Tensor, pr: torch.Tensor, s: torch.Tensor, binary: bool, need_gx: bool
                  ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    need_gx = bool(need_gx and not binary)
    impl = _impl(resolve_lang(x.device.type))
    if impl is None:
        gx, gw, gp, gs = reference.slot_backward_pool(gy, x, leaf, pos, w, pr, s, binary, need_gx)
    else:
        gx, gw, gp, gs = impl.slot_pool_bwd(gy, x, leaf, pos, arg, w, pr, s, binary, need_gx)
    if gx is None:
        gx = gw.new_empty(0)
    return gx, gw, gp, gs


@slot_pool_bwd.register_fake
def _(gy, x, leaf, pos, arg, w, pr, s, binary, need_gx):
    gx = x.new_empty(x.shape if (need_gx and not binary) else (0,), dtype=torch.float32)
    return gx, torch.empty_like(w), torch.empty_like(pr), torch.empty_like(s)


def _slot_pool_setup(ctx, inputs, output):
    x, leaf, pos, w, pr, s, binary, need_arg = inputs
    _, arg = output
    ctx.save_for_backward(x, leaf, pos, arg, w, pr, s)
    ctx.binary = binary


def _slot_pool_backward(ctx, gy, _garg):
    x, leaf, pos, arg, w, pr, s = ctx.saved_tensors
    need_gx = bool(ctx.needs_input_grad[0])
    gx, gw, gp, gs = slot_pool_bwd(gy, x, leaf, pos, arg, w, pr, s, ctx.binary, need_gx)
    gx = gx.to(x.dtype) if need_gx else None
    return gx, None, None, gw, gp, gs, None, None


slot_pool_fwd.register_autograd(_slot_pool_backward, setup_context=_slot_pool_setup)


def slot_mix_pool(x: torch.Tensor, leaf, pos, w, pr, s, binary: bool) -> torch.Tensor:
    """Run the fused slot-mixture op with a learned window pool; returns y (B, N, Q) (see `slot_mix`; `s` (N,))."""
    need_arg = bool(torch.is_grad_enabled() and (w.requires_grad or x.requires_grad or pr.requires_grad
                                                 or s.requires_grad))
    y, _ = slot_pool_fwd(x, leaf, pos, w, pr, s, binary, need_arg)
    return y


# ----------------------------------------------------------------------------------
# Hard window pool with a type per channel (OR = max, AND = min) on the fused tree: evaluation and frozen layers
# only, no gradient.
#
#   tree_andpool_fwd(x, leaf, pos, w, andmask, depth, binary, out_bf16) -> y
# ----------------------------------------------------------------------------------

@torch.library.custom_op("torchlogix::tree_andpool_fwd", mutates_args=())
def tree_andpool_fwd(x: torch.Tensor, leaf: torch.Tensor, pos: torch.Tensor, w: torch.Tensor,
                     andmask: torch.Tensor, depth: int, binary: bool, out_bf16: bool) -> torch.Tensor:
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    impl = _impl(resolve_lang(x.device.type))
    if impl is None:
        y, _ = reference.forward(x, leaf, pos, w, depth, binary, out_dtype, None, andmask.bool())
        return y.contiguous()
    return impl.tree_andpool(x, leaf, pos, w, andmask, depth, binary, out_dtype)


@tree_andpool_fwd.register_fake
def _(x, leaf, pos, w, andmask, depth, binary, out_bf16):
    return x.new_empty((x.shape[0], leaf.shape[0], pos.shape[0]),
                       dtype=torch.bfloat16 if out_bf16 else torch.float32)


def tree_andpool(x: torch.Tensor, leaf, pos, w, andmask, depth: int, binary: bool, out_bf16: bool) -> torch.Tensor:
    """Run the fused tree op whose window reduction is OR (max) or AND (min) per channel; returns y (B, K, Q).

    andmask: (K,) bool, True where the channel's window reduction is the minimum
    Raises when a gradient would be needed: the learned pool's hard form has none.
    """
    if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad):
        raise RuntimeError("tree_andpool is the hard (OR / AND) form and has no gradient: run it in eval mode or under no_grad")
    return tree_andpool_fwd(x, leaf, pos, w, andmask.to(torch.uint8), depth, binary, out_bf16)
