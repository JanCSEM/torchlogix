"""Fused slot-mixture op: forward and gradients against the K per-slot tree ops plus a torch weighted sum and
max pool (CPU reference implementation); the Triton kernels against that reference (CUDA only)."""
import pytest
import torch
import torch.nn.functional as F

from torchlogix.kernels import ops
from torchlogix.kernels.plan import identity_table, pool_table

B, N, SRC, H, W = 3, 5, 40, 6, 6


def case(k, pooled, binary, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand(B, SRC, generator=g) > 0.5).float() if binary else torch.rand(B, SRC, generator=g)
    leaf = torch.randint(SRC, (k * N, H * W, 2, 1), generator=g, dtype=torch.int32)
    pos, hw = (pool_table(H, W, 2, 2, 1, False) if pooled else (identity_table(H * W), (H, W)))
    w = torch.randn(k * N * 4, generator=g)
    pr = torch.softmax(torch.randn(k, N, generator=g), 0)
    return x, leaf, pos, hw, w, pr


def composition(x, leaf, w, pr, hw, pooled, binary, pool=(2, 2, 1)):
    """One tree op over all K*N gates, weighted sum over K, then max_pool2d (the path the layer used before)."""
    k = pr.shape[0]
    y = ops.tree(x.to(torch.uint8) if binary else x, leaf, identity_table(H * W), w, 1, binary, False)
    out = (y.view(B, k, N, -1) * pr[None, :, :, None]).sum(1).view(B, N, H, W)
    return F.max_pool2d(out, pool[0], pool[1], pool[2]) if pooled else out


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("k", [1, 4, 8])
def test_the_slot_mix_op_equals_per_slot_trees_weighted_and_pooled_in_forward_and_gradients(k, pooled, binary):
    x, leaf, pos, hw, w, pr = case(k, pooled, binary)
    xs = [x.clone().requires_grad_(not binary) for _ in range(2)]
    ws = [w.clone().requires_grad_(True) for _ in range(2)]
    ps = [pr.clone().requires_grad_(True) for _ in range(2)]
    ref = composition(xs[0], leaf, ws[0], ps[0], hw, pooled, binary)
    got = ops.slot_mix(xs[1].to(torch.uint8) if binary else xs[1], leaf, pos, ws[1], ps[1], binary).view(B, N, *hw)
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
    gy = torch.randn(ref.shape, generator=torch.Generator().manual_seed(1))
    ref.backward(gy), got.backward(gy)
    torch.testing.assert_close(ws[1].grad, ws[0].grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(ps[1].grad, ps[0].grad, rtol=1e-4, atol=1e-5)
    if not binary:
        torch.testing.assert_close(xs[1].grad, xs[0].grad, rtol=1e-4, atol=1e-5)


def test_one_slot_with_probability_one_is_the_plain_tree_op():
    x, leaf, pos, hw, w, _ = case(1, True, False)
    pr = torch.ones(1, N)
    plain = ops.tree(x, leaf, pos, w, 1, False, False)
    torch.testing.assert_close(ops.slot_mix(x, leaf, pos, w, pr, False), plain, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU and triton")
@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("k", [4, 8])
def test_the_triton_slot_mix_kernels_equal_the_cpu_reference(k, pooled, binary):
    x, leaf, pos, hw, w, pr = case(k, pooled, binary)
    if binary:
        x = x.to(torch.uint8)
    runs = []
    for dev in ("cpu", "cuda"):
        xx, ww, pp = x.to(dev), w.to(dev).requires_grad_(True), pr.to(dev).requires_grad_(True)
        xx = xx.requires_grad_(not binary)
        y = ops.slot_mix(xx, leaf.to(dev), pos.to(dev), ww, pp, binary)
        gy = torch.randn(y.shape, generator=torch.Generator().manual_seed(1)).to(dev)
        y.backward(gy)
        runs.append([t.detach().cpu() for t in (y, ww.grad, pp.grad) + (() if binary else (xx.grad,))])
    for a, b in zip(*runs):
        torch.testing.assert_close(b, a, rtol=1e-4, atol=1e-5)
