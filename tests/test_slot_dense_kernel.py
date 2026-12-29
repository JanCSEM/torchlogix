"""Slot mixture at one position (dense layers): its Triton kernels against the windowed kernels, which computed
this case before, and against the CPU reference (CUDA only)."""
import pytest
import torch

from torchlogix.kernels import ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU and triton")

K = 4
# (inputs, gates): fewer and more gates than inputs, and an input vector longer than 65,536
SIZES = [(37, 11), (500, 1300), (70001, 3000)]
# one sample, a partial block, one full block and a last batch block that is not full
BATCHES = [1, 5, 128, 200]
# (binary, need_gx): a float input with and without an input gradient, and binary bits
INPUTS = [(False, True), (False, False), (True, False)]


def case(src, n, b, binary, k=K):
    """Random inputs, wiring, tables, probabilities and output gradient on the GPU."""
    g = torch.Generator().manual_seed(src + n + b)
    x = torch.rand(b, src, generator=g)
    x = (x > 0.5).to(torch.uint8) if binary else x
    leaf = torch.randint(src, (k * n, 1, 2, 1), generator=g, dtype=torch.int32)
    pos = torch.zeros(1, 1, dtype=torch.int32)
    w = torch.randn(k * n * 4, generator=g)
    pr = torch.softmax(torch.randn(k, n, generator=g), 0)
    gy = torch.randn(b, n, 1, generator=g)
    return [t.cuda() for t in (x, leaf, pos, w, pr, gy)]


@pytest.mark.parametrize("binary, need_gx", INPUTS, ids=["float-input-grad", "float-no-input-grad", "binary"])
@pytest.mark.parametrize("k", [4, 16])
@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("src, n", SIZES)
def test_the_one_position_kernels_equal_the_windowed_kernels(src, n, batch, k, binary, need_gx):
    from torchlogix.kernels import triton_tree as tt
    x, leaf, pos, w, pr, gy = case(src, n, batch, binary, k)
    y_old, _ = tt._slot_windowed_fwd(x, leaf, pos, w, pr, binary, False)
    y_new, arg = tt.slot_fwd(x, leaf, pos, w, pr, binary, True)
    assert torch.equal(y_new, y_old)
    assert arg.numel() == 0
    old = tt._slot_windowed_bwd(gy, x, leaf, pos, arg, w, pr, binary, need_gx)
    new = tt.slot_bwd(gy, x, leaf, pos, arg, w, pr, binary, need_gx)
    assert bool(new[0].numel()) == need_gx
    for name, a, b_ in zip(("grad_x", "grad_w", "grad_pr"), new, old):
        assert a.shape == b_.shape
        if not a.numel():
            continue
        diff = (a - b_).abs().max().item() / b_.abs().max().item()
        print(f"{name} src={src} n={n} batch={batch} k={k} binary={binary} need_gx={need_gx}: "
              f"relative max difference {diff:.2e}")
        assert diff < 1e-5


@pytest.mark.parametrize("binary", [False, True])
@pytest.mark.parametrize("batch", [5, 200])
def test_autograd_through_the_one_position_kernels_equals_the_cpu_reference(batch, binary):
    x, leaf, pos, w, pr, gy = case(500, 1300, batch, binary)
    runs = []
    for dev in ("cpu", "cuda"):
        xx, ww, pp = (t.detach().to(dev).clone().requires_grad_(g) for t, g in ((x, not binary), (w, True), (pr, True)))
        y = ops.slot_mix(xx, leaf.to(dev), pos.to(dev), ww, pp, binary)
        y.backward(gy.to(dev))
        runs.append([t.detach().cpu() for t in (y, ww.grad, pp.grad) + (() if binary else (xx.grad,))])
    for a, b_ in zip(*runs):
        torch.testing.assert_close(b_, a, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("pooled_positions", [(1, 1), (4, 1), (4, 4)])
def test_only_one_position_without_a_window_takes_the_one_position_kernels(pooled_positions, monkeypatch):
    from torchlogix.kernels import triton_tree as tt
    positions, window = pooled_positions
    called = []
    for name in ("_slot_dense_fwd", "_slot_windowed_fwd"):
        inner = getattr(tt, name)
        monkeypatch.setattr(tt, name, lambda *a, _inner=inner, _name=name: called.append(_name) or _inner(*a))
    x = torch.rand(3, 20).cuda()
    leaf = torch.randint(20, (K * 5, positions, 2, 1), dtype=torch.int32).cuda()
    pos = torch.arange(positions, dtype=torch.int32).view(positions // window, window).cuda()
    tt.slot_fwd(x, leaf, pos, torch.randn(K * 5 * 4).cuda(), torch.softmax(torch.randn(K, 5), 0).cuda(), False, False)
    assert called == ["_slot_dense_fwd" if positions == 1 else "_slot_windowed_fwd"]
