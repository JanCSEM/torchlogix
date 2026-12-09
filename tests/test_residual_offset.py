"""weight_init="residual" with residual_offset: the light init is the wire A at +-offset plus N(0, 1)."""

import pytest
import torch

from torchlogix.parametrization import (
    LightLUTParametrization, RawLUTParametrization, WarpLUTParametrization)


def init(offset=None, seed=0, n=64):
    kw = {} if offset is None else {"residual_offset": offset}
    p = LightLUTParametrization(lut_rank=2, weight_init="residual", **kw)
    torch.manual_seed(seed)
    return p.init_weights(n, "cpu")


def test_default_offset_is_the_literal_three_bitwise():
    torch.manual_seed(0)
    w = torch.randn(64, 4)
    w[:, :2] -= 3
    w[:, 2:] += 3
    assert torch.equal(init(), w)
    assert torch.equal(init(3.0), w)


def test_offset_moves_only_the_mean_not_the_noise():
    a, b = init(3.0), init(2.0)
    shift = torch.tensor([1.0, 1.0, -1.0, -1.0])
    assert torch.allclose(b - a, shift.expand_as(a), atol=1e-6)


@pytest.mark.parametrize("cls", [RawLUTParametrization, WarpLUTParametrization])
def test_raw_and_warp_refuse_a_non_default_offset(cls):
    cls(lut_rank=2, weight_init="residual")
    with pytest.raises(ValueError, match="residual_offset"):
        cls(lut_rank=2, weight_init="residual", residual_offset=2.0)
