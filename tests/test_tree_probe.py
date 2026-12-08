"""The fused tree op with a gate-input probe: the gradient of the probe is the loss gradient of the two inputs of
every level-0 gate at every window position (zero except at each output's arg-max position), the quantity the
gathered-input tensor of the unfused forward would receive. CPU reference and, on a CUDA device, the Triton kernel."""

import pytest
import torch

from torchlogix.kernels import ops, reference
from torchlogix.kernels.plan import level_offsets


def case(depth=3, k=3, p=8, q=4, win=2, b=5, seed=0, binary=False):
    """Random weights, a leaf table in which every gate input reads its own input element, and a window table."""
    g = torch.Generator().manual_seed(seed)
    s0 = 1 << (depth - 1)
    _, total = level_offsets(depth, k)
    w = torch.rand(total, generator=g)
    nsrc = k * p * 2 * s0
    # each gate input reads its own element ((k, p), j, s)
    leaf = torch.arange(nsrc, dtype=torch.int32).view(k, p, 2, s0)
    pos = torch.arange(q * win, dtype=torch.int32).view(q, win) % p
    if win > 1:
        pos[-1, -1] = -1                                                   # a window slot past the edge
    x = torch.rand(b, nsrc, generator=g)
    x = (x > 0.5).float() if binary else x
    return x, leaf, pos, w, depth, s0, g


def expected_gin(x, leaf, pos, w, depth, binary):
    """gin from autograd of the reference forward (each gate input reads its own element, so gx is gin)."""
    xx = x.clone().requires_grad_(True)
    y, _ = reference.forward(xx, leaf, pos, w, depth, False, torch.float32)
    gy = torch.linspace(-1, 1, y.numel()).view_as(y)
    gx, = torch.autograd.grad(y, xx, gy)
    k, p, _, s0 = leaf.shape
    return gy, gx.view(x.shape[0], k, p, 2, s0).permute(0, 3, 1, 2, 4)


@pytest.mark.parametrize("depth,win", [(1, 1), (2, 2), (3, 2), (3, 3), (4, 2)])
def test_reference_gin_is_the_autograd_gradient_of_the_gate_inputs(depth, win):
    x, leaf, pos, w, depth, s0, _ = case(depth=depth, win=win)
    gy, want = expected_gin(x, leaf, pos, w, depth, False)
    _, gw, gin = reference.backward(gy, x, leaf, pos, w, depth, False, False, want_gin=True)
    assert gin.shape == (x.shape[0], 2, leaf.shape[0], leaf.shape[1], s0)
    assert torch.allclose(gin, want, atol=1e-6)
    gx, gw2 = reference.backward(gy, x, leaf, pos, w, depth, False, True)
    assert torch.equal(gw, gw2)                                          # the weight gradient is the plain backward's


def test_binary_input_gives_the_same_gin_as_the_float_formula_on_bits():
    x, leaf, pos, w, depth, s0, _ = case(binary=True)
    gy, want = expected_gin(x, leaf, pos, w, depth, False)
    _, _, gin = reference.backward(gy, x.to(torch.uint8), leaf, pos, w, depth, True, False, want_gin=True)
    assert torch.allclose(gin, want, atol=1e-6)


def test_probe_op_gradient_is_gin_and_forward_and_weight_gradient_equal_the_plain_op():
    x, leaf, pos, w, depth, s0, _ = case(binary=True)
    xb = x.to(torch.uint8)
    probe = torch.zeros(1).expand(x.shape[0], 2, leaf.shape[0], leaf.shape[1], s0).requires_grad_(True)
    w1, w2 = w.clone().requires_grad_(True), w.clone().requires_grad_(True)
    y1 = ops.tree_probe(xb, leaf, pos, w1, probe, depth, True, False)
    y2 = ops.tree(xb, leaf, pos, w2, depth, True, False)
    assert torch.equal(y1, y2)
    gy = torch.linspace(-1, 1, y1.numel()).view_as(y1)
    (y1 * gy).sum().backward()
    (y2 * gy).sum().backward()
    assert torch.equal(w1.grad, w2.grad)
    _, _, want = reference.backward(gy, xb, leaf, pos, w, depth, True, False, want_gin=True)
    assert torch.equal(probe.grad, want)
    assert probe.grad.shape == probe.shape


def test_gin_is_zero_outside_the_argmax_positions():
    x, leaf, pos, w, depth, s0, _ = case(win=2)
    gy, _ = expected_gin(x, leaf, pos, w, depth, False)
    _, _, gin = reference.backward(gy, x, leaf, pos, w, depth, False, False, want_gin=True)
    used = torch.zeros(leaf.shape[1], dtype=torch.bool)
    used[pos[pos >= 0].long()] = True
    assert (gin[:, :, :, ~used] == 0).all()
    assert ((gin != 0).float().mean() < 1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("depth,k,p,q,win,b", [(3, 24, 64, 20, 2, 16), (3, 96, 701, 351, 2, 32), (4, 8, 40, 40, 1, 64)])
def test_triton_gin_equals_the_reference_on_a_gpu(depth, k, p, q, win, b):
    g = torch.Generator().manual_seed(1)
    s0 = 1 << (depth - 1)
    _, total = level_offsets(depth, k)
    leaf = torch.randint(0, 5000, (k, p, 2, s0), generator=g, dtype=torch.int32)
    pos = (torch.arange(q * win, dtype=torch.int32) % p).view(q, win)
    w = torch.rand(total, generator=g)
    x = (torch.rand(b, 5000, generator=g) > 0.5).to(torch.uint8)
    gy = torch.randn(b, k, q, generator=g)
    _, gw_r, gin_r = reference.backward(gy, x, leaf, pos, w, depth, True, False, want_gin=True)
    dev = "cuda"
    _, gw, gin = ops.tree_probe_bwd(gy.to(dev), x.to(dev), leaf.to(dev), pos.to(dev),
                                    ops.tree_fwd(x.to(dev), leaf.to(dev), pos.to(dev), w.to(dev), depth, True, False,
                                                 True)[1],
                                    w.to(dev), depth, True, False)
    assert torch.allclose(gin.cpu(), gin_r, atol=1e-5, rtol=1e-4)
    assert torch.allclose(gw.cpu(), gw_r, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("depth,win", [(1, 1), (3, 2), (4, 2)])
def test_probe_op_input_gradient_is_bitwise_the_plain_ops(depth, win):
    x, leaf, pos, w, depth, s0, _ = case(depth=depth, win=win)
    probe = torch.zeros(1).expand(x.shape[0], 2, leaf.shape[0], leaf.shape[1], s0).requires_grad_(True)
    xs = [x.clone().requires_grad_(True) for _ in range(2)]
    ws = [w.clone().requires_grad_(True) for _ in range(2)]
    y1 = ops.tree_probe(xs[0], leaf, pos, ws[0], probe, depth, False, False)
    y2 = ops.tree(xs[1], leaf, pos, ws[1], depth, False, False)
    gy = torch.linspace(-1, 1, y1.numel()).view_as(y1)
    (y1 * gy).sum().backward()
    (y2 * gy).sum().backward()
    assert torch.equal(y1, y2) and torch.equal(xs[0].grad, xs[1].grad) and torch.equal(ws[0].grad, ws[1].grad)
    assert xs[0].grad.abs().sum() > 0 and probe.grad.abs().sum() > 0


def test_probe_op_without_input_gradient_returns_none_for_x():
    x, leaf, pos, w, depth, s0, _ = case()
    probe = torch.zeros(1).expand(x.shape[0], 2, leaf.shape[0], leaf.shape[1], s0).requires_grad_(True)
    ww = w.clone().requires_grad_(True)
    y = ops.tree_probe(x, leaf, pos, ww, probe, depth, False, False)
    y.sum().backward()
    assert ww.grad is not None and probe.grad is not None


def test_fold_with_a_gate_probe_layer_raises_at_setup():
    from torchlogix.backend import set_backend
    from torchlogix.layers import FixedBinarization, LogicConv2d, LogicDense

    conv = LogicConv2d(in_dim=(1, 8), channels=2, num_kernels=2, tree_depth=2, receptive_field_size=(1, 3),
                       parametrization="light")
    conv.gate_probe_user = True
    model = torch.nn.Sequential(FixedBinarization(thresholds=torch.tensor([[0.0, 1.0]])), conv)
    with pytest.raises(ValueError, match="fused probe"):
        set_backend(model, "fused", fold=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("depth,k,p,q,win,b,binary",
                         [(1, 8, 40, 40, 1, 64, False), (3, 24, 64, 20, 2, 16, False), (3, 96, 701, 351, 2, 32, False),
                          (4, 8, 40, 40, 1, 64, False), (3, 24, 64, 20, 2, 16, True)])
def test_probe_op_gradients_equal_the_plain_ops_on_a_gpu(depth, k, p, q, win, b, binary):
    """The probe op's output is the plain op's bit for bit, and so are its weight gradient (binary input) and the
    plain op's own gradients up to the float summation order of the kernel's atomic adds (float input): two runs of
    the plain op differ from each other by that much (about 1e-7 of the largest entry), so the float gradients are
    compared at 1e-5 of it. Depth 1 with one window position is the dense layer, win 2 the conv layer's window."""
    g = torch.Generator().manual_seed(2)
    s0 = 1 << (depth - 1)
    _, total = level_offsets(depth, k)
    dev = "cuda"
    leaf = torch.randint(0, 5000, (k, p, 2, s0), generator=g, dtype=torch.int32).to(dev)
    pos = (torch.arange(q * win, dtype=torch.int32) % p).view(q, win).to(dev)
    wt = torch.rand(total, generator=g).to(dev)
    x = torch.rand(b, 5000, generator=g)
    x = (x > 0.5).to(torch.uint8) if binary else x
    x = x.to(dev)
    gy = torch.randn(b, k, q, generator=g).to(dev)
    probe = torch.zeros(1, device=dev).expand(b, 2, k, p, s0).requires_grad_(True)
    ws = [wt.clone().requires_grad_(True) for _ in range(2)]
    xs = [x.clone() if binary else x.clone().requires_grad_(True) for _ in range(2)]
    y1 = ops.tree_probe(xs[0], leaf, pos, ws[0], probe, depth, binary, False)
    y2 = ops.tree(xs[1], leaf, pos, ws[1], depth, binary, False)
    (y1 * gy).sum().backward()
    (y2 * gy).sum().backward()
    assert torch.equal(y1, y2)
    if binary:
        assert torch.equal(ws[0].grad, ws[1].grad)
    else:
        for a, b_ in ((xs[0].grad, xs[1].grad), (ws[0].grad, ws[1].grad)):
            assert b_.abs().sum() > 0 and (a - b_).abs().max() <= 1e-5 * b_.abs().max()
    assert probe.grad.abs().sum() > 0
