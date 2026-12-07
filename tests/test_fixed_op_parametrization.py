"""FixedOpLUTParametrization: the 16 two-input functions held fixed, a gate's weight is its function index.

The order is the one of RawLUTParametrization (index 3 passes the first input), the training forward is the exact
multilinear relaxation, and the opt-in `backend_exempt` flag leaves a layer on its torch forward under a fused backend.
"""

import pytest
import torch

from torchlogix.functional import compute_all_logic_ops_vectorized
from torchlogix.layers import LogicDense
from torchlogix.parametrization import FixedOpLUTParametrization, RawLUTParametrization, setup_parametrization


def test_registered_under_its_name_and_rejects_unsupported_settings():
    assert isinstance(setup_parametrization("fixed-op", 2), FixedOpLUTParametrization)
    for kw in ({"forward_sampling": "hard"}, {"weight_init": "residual"}):
        with pytest.raises(ValueError):
            FixedOpLUTParametrization(2, **kw)
    with pytest.raises(ValueError):
        FixedOpLUTParametrization(4)


def test_every_function_forward_equals_the_raw_basis_relaxation():
    """Function i of the fixed-op class is the i-th of the 16 functions of `compute_all_logic_ops_vectorized`."""
    p = FixedOpLUTParametrization(2)
    a, b = torch.rand(9), torch.rand(9)
    ref = compute_all_logic_ops_vectorized(a, b)                  # (9, 16)
    x = torch.stack([a, b], 1)[:, :, None]                        # (batch, rank, gates)
    for i in range(16):
        y = p(x, torch.tensor([i]), True, "n,bn->bn")[:, 0]
        assert torch.allclose(y, ref[:, i], atol=1e-6), i


def test_tables_are_the_boolean_functions_at_binary_inputs():
    p = FixedOpLUTParametrization(2)
    w = torch.arange(16)
    t = p.table(w)
    assert t.shape == (16, 4) and set(t.unique().tolist()) == {0.0, 1.0}
    assert t[3].tolist() == [0, 0, 1, 1] and t[5].tolist() == [0, 1, 0, 1]      # a, b
    assert t[1].tolist() == [0, 0, 0, 1] and t[7].tolist() == [0, 1, 1, 1]      # and, or
    assert torch.equal(p.get_luts(w), t.bool()) and torch.equal(p.get_luts_and_ids(w)[1], w)
    assert torch.equal(p.logits(w) > 0, t.bool()) and p.logits(w).abs().unique().tolist() == [1.0]
    assert p.logits(w, scale=16.0).abs().unique().tolist() == [16.0]
    for a in (0, 1):
        for b in (0, 1):
            x = torch.tensor([[[float(a)]], [[float(b)]]]).transpose(0, 1)       # (1, 2, 1)
            y = p(x.expand(1, 2, 16).contiguous(), w, False, "n,bn->bn")
            assert torch.equal(y[0], t[:, 2 * a + b])


def test_function_order_matches_the_raw_parametrization():
    """The Raw layer's argmax index and the fixed-op index name the same table."""
    raw = RawLUTParametrization(2)
    fixed = FixedOpLUTParametrization(2)
    w = torch.eye(16)
    assert torch.equal(raw.get_luts(w).bool(), fixed.get_luts(torch.arange(16)))


def test_init_gives_each_function_once_per_sixteen_gates():
    w = FixedOpLUTParametrization(2).init_weights(40, "cpu")
    assert w.dtype == torch.int64 and w[:16].tolist() == list(range(16)) and w[32:40].tolist() == list(range(8))


def test_raw_residual_probability_can_start_the_pass_through_function_at_a_chosen_probability():
    """With residual_probability (R + 7) / (R + 15) the pass-through of Raw's residual init has probability R / (R + 15)."""
    r = 135.0
    p = RawLUTParametrization(2, weight_init="residual", residual_probability=(r + 7) / (r + 15))
    prob = torch.softmax(p.init_weights(3, "cpu"), -1)
    assert torch.allclose(prob[:, 3], torch.full((3,), 0.9), atol=1e-6)
    assert torch.allclose(prob[:, 0], torch.full((3,), 0.1 / 15), atol=1e-6)


def test_backend_exempt_layer_stays_on_its_torch_forward_under_a_fused_backend():
    from torchlogix.backend import set_backend
    plain = LogicDense(8, 6, parametrization="light")
    raw = LogicDense(6, 4, parametrization="raw")
    seq = torch.nn.Sequential(plain, raw)
    with pytest.raises(ValueError, match="light"):
        set_backend(seq, "lookup")
    raw.backend_exempt = True
    set_backend(seq, "lookup")
    assert raw._lut is None and plain._lut is not None
    assert seq(torch.rand(3, 8).round()).shape == (3, 4)
