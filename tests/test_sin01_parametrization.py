"""Tests for periodic sin01 truth-table entry activation in LightLUTParametrization."""

import math

import pytest
import torch

from torchlogix.functional import sigmoid, sin01
from torchlogix.parametrization import (
    FixedOpLUTParametrization,
    LightLUTParametrization,
    RawLUTParametrization,
    WarpLUTParametrization,
    setup_parametrization,
)


def test_sin01_values_ste_and_temperature():
    z = torch.tensor([-4.5, -math.pi, -math.pi / 2, -0.5, 0.0, 0.5, math.pi / 2, math.pi, 4.5],
                     requires_grad=True)
    y = sin01(z, hard=False, tau=1.0)
    expected = 0.5 * (1.0 + torch.sin(z))
    torch.testing.assert_close(y, expected, rtol=0, atol=1e-6)  # float32 trig rounding
    y.sum().backward()
    torch.testing.assert_close(z.grad, 0.5 * torch.cos(z), rtol=0, atol=1e-6)

    # Straight-through hard mode uses sin(z / tau) > 0 for forward and smooth sin01 gradient for backward.
    z_h = torch.tensor([-4.5, -2.0, 0.0, 2.0, 4.5], requires_grad=True)
    y_h = sin01(z_h, hard=True, tau=1.5)
    assert torch.equal(y_h, (torch.sin(z_h / 1.5) > 0).float())
    y_h.sum().backward()
    torch.testing.assert_close(z_h.grad, 0.5 / 1.5 * torch.cos(z_h / 1.5), rtol=0, atol=1e-6)


def test_sigmoid_default_is_bitwise_unchanged():
    p = setup_parametrization("light", 2)
    assert p.entry_activation == "sigmoid"

    w = torch.tensor([[-4.5, -2.0, 0.0, 2.0], [4.5, -0.1, 0.1, 120.0]], requires_grad=True)
    torch.manual_seed(7)
    init_default = p.init_weights(32, "cpu")
    p_explicit = setup_parametrization("light", 2, entry_activation="sigmoid")
    torch.manual_seed(7)
    init_explicit = p_explicit.init_weights(32, "cpu")
    assert torch.equal(init_default, init_explicit)

    assert torch.equal(p._sample_train(w), sigmoid(w, tau=1.0, hard=False))
    assert torch.equal(p._sample_eval(w), (w > 0).to(dtype=torch.float32))
    assert torch.equal(p.hard_table(w), w > 0)
    assert torch.equal(p.get_luts(w), w > 0)

    committed = torch.tensor([[True, False, True, False]])
    assert torch.equal(p.freeze_value(committed), torch.tensor([[120.0, -120.0, 120.0, -120.0]]))


@pytest.mark.parametrize("tau", [1.0, 2.0])
def test_sin01_init_matches_sigmoid_probabilities(tau):
    # residual-frac: exact scalar probability match and non-zero initial slope
    p_sig = LightLUTParametrization(2, weight_init="residual-frac", residual_frac=0.95, residual_logit=4.0,
                                    temperature=tau, entry_activation="sigmoid")
    p_sin = LightLUTParametrization(2, weight_init="residual-frac", residual_frac=0.95, residual_logit=4.0,
                                    temperature=tau, entry_activation="sin01")
    torch.manual_seed(11)
    w_sig = p_sig.init_weights(128, "cpu")
    torch.manual_seed(11)
    w_sin = p_sin.init_weights(128, "cpu")
    prob_sig_unit = torch.sigmoid(w_sig)
    prob_sin = p_sin._sample_train(w_sin)
    # float32 sigmoid/sin/asin rounding
    torch.testing.assert_close(prob_sin, prob_sig_unit, rtol=0, atol=1e-6)
    expected_lam = math.asin(2.0 * torch.sigmoid(torch.tensor(4.0, dtype=torch.float64)).item() - 1.0) * tau
    torch.testing.assert_close(w_sin.abs(), torch.full_like(w_sin, expected_lam), rtol=0, atol=1e-6)
    assert torch.equal(p_sin.hard_table(w_sin), p_sig.hard_table(w_sig))

    # residual: same initial probability distribution per element, strictly inside (-pi/2, pi/2) * tau
    p_sig_r = LightLUTParametrization(2, weight_init="residual", residual_offset=3.0, temperature=tau,
                                      entry_activation="sigmoid")
    p_sin_r = LightLUTParametrization(2, weight_init="residual", residual_offset=3.0, temperature=tau,
                                      entry_activation="sin01")
    torch.manual_seed(13)
    wr_sig = p_sig_r.init_weights(256, "cpu")
    torch.manual_seed(13)
    wr_sin = p_sin_r.init_weights(256, "cpu")
    torch.testing.assert_close(p_sin_r._sample_train(wr_sin), torch.sigmoid(wr_sig), rtol=0, atol=1e-5)
    assert (wr_sin.abs() < (math.pi / 2.0) * tau).all()
    assert torch.equal(p_sin_r.hard_table(wr_sin), p_sig_r.hard_table(wr_sig))

    # random: sin01(w / tau) equals the uniform draw U(0, 1)
    p_sig_u = LightLUTParametrization(2, weight_init="random", temperature=tau, entry_activation="sigmoid")
    p_sin_u = LightLUTParametrization(2, weight_init="random", temperature=tau, entry_activation="sin01")
    torch.manual_seed(17)
    u = torch.rand(256, 4)
    torch.manual_seed(17)
    wu_sin = p_sin_u.init_weights(256, "cpu")
    torch.testing.assert_close(p_sin_u._sample_train(wu_sin), u, rtol=0, atol=1e-6)
    assert (wu_sin.abs() < (math.pi / 2.0) * tau).all()
    torch.manual_seed(17)
    assert torch.equal(p_sig_u.init_weights(256, "cpu"), u)


@pytest.mark.parametrize("tau", [1.0, 2.0])
def test_sin01_wrapped_angles_and_freeze_value(tau):
    p = LightLUTParametrization(2, temperature=tau, entry_activation="sin01")
    # Values spanning |w / tau| > pi so sign(w) disagrees with sign(sin(w / tau)).
    w = torch.tensor([[-4.5, -2.0, 0.0, 2.0], [4.5, 6.0, -6.0, 3.5]]) * tau
    expected = torch.sin(w / tau) > 0
    assert not torch.equal(expected, w > 0)
    assert torch.equal(p.hard_table(w), expected)
    assert torch.equal(p._sample_eval(w), expected.to(dtype=torch.float32))
    assert torch.equal(p.get_luts(w), expected)
    luts, ids = p.get_luts_and_ids(w)
    assert torch.equal(luts, expected)
    want_ids = (expected.long() * torch.tensor([8, 4, 2, 1])).sum(dim=1)
    assert torch.equal(ids, want_ids)

    fv = p.freeze_value(expected).requires_grad_(True)
    probs = p._sample_train(fv)
    torch.testing.assert_close(probs, expected.to(dtype=torch.float32), rtol=0, atol=1e-6)
    assert torch.equal(p.hard_table(fv), expected)
    probs.sum().backward()
    torch.testing.assert_close(fv.grad, torch.zeros_like(fv), rtol=0, atol=1e-6)


def test_entry_activation_validation_rejects_invalid_combinations():
    with pytest.raises(ValueError, match="entry_activation"):
        LightLUTParametrization(2, entry_activation="tanh")
    for mode in ("gumbel_soft", "gumbel_hard"):
        with pytest.raises(ValueError, match="forward_sampling"):
            LightLUTParametrization(2, entry_activation="sin01", forward_sampling=mode)
    for cls, rank, extra in (
        (RawLUTParametrization, 2, {}),
        (WarpLUTParametrization, 2, {}),
        (FixedOpLUTParametrization, 2, {"weight_init": "one-of-each"}),
    ):
        with pytest.raises(ValueError, match="entry_activation"):
            cls(rank, entry_activation="sin01", **extra)
