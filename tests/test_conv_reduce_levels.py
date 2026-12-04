"""LogicConv2d tree reduction: `_reduce_levels` on the level-0 output is the rest of the plain torch forward, bit for bit
in value and in gradients, at tree depths 1 to 4, and a hand-written copy of the level loop gives the same maps."""
import pytest
import torch

from torchlogix.layers import LogicConv2d


def conv(depth, seed=0):
    torch.manual_seed(seed)
    c = LogicConv2d(in_dim=(6, 8), channels=4, num_kernels=5, tree_depth=depth, receptive_field_size=(2, 3),
                    padding=(0, 1), parametrization="light")
    with torch.no_grad():
        for w in c.tree_weights:
            w.copy_(torch.randn(w.shape))
    return c


def level_0(c, x):
    x = c.connections(c._pad(x), 0)
    return c.parametrization.forward(x, c.tree_weights[0], c.training, contraction="fc,bcsf->bcsf")


def written_out(c, x):
    """The level loop spelled out, independent of `_reduce_levels`."""
    x = level_0(c, x)
    for level in range(1, c.tree_depth):
        x = c.connections(x, level).movedim(-2, 1)
        x = c.parametrization.forward(x, c.tree_weights[level], c.training, contraction="fc,bcsf->bcsf")
    return x.view(x.shape[0], x.shape[1], *c.kernel_positions)


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
@pytest.mark.parametrize("training", [True, False])
def test_the_plain_forward_equals_the_level_loop_written_out_in_value_and_gradients(depth, training):
    c, x = conv(depth).train(training), (torch.rand(3, 4, 6, 8) > 0.5).float()
    want = written_out(c, x)
    got = c._forward_torch(x)
    assert got.shape == (3, 5, *c.kernel_positions) and torch.equal(got, want)
    if not training:                                   # the hard forward carries no gradient
        return
    grads = []
    for out in (got, want):
        c.zero_grad()
        out.pow(2).sum().backward(retain_graph=True)
        grads.append([w.grad.clone() for w in c.tree_weights])
    assert all(torch.equal(a, b) for a, b in zip(*grads))


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_reduce_levels_on_the_level_0_output_is_the_rest_of_the_plain_forward(depth):
    c, x = conv(depth).train(), (torch.rand(3, 4, 6, 8) > 0.5).float()
    assert torch.equal(c._reduce_levels(level_0(c, x)), c._forward_torch(x))
