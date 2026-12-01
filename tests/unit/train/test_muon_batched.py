"""Batched Muon matches the per-parameter reference update."""

import pytest
import torch
from torch.optim._muon import _zeropower_via_newtonschulz

from speculators.train import muon as muon_mod
from speculators.train.muon import Muon

COEFFICIENTS = (3.4445, -4.7750, 2.0315)
ATOL = 2e-3
RTOL = 2e-2


def _grad(rows: int, cols: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(0)
    noise = torch.randn(rows, cols, generator=gen) * 0.01
    u = torch.randn(rows, 1, generator=gen)
    v = torch.randn(1, cols, generator=gen)
    return noise + 0.05 * u * v


def _step_pair(weights, *, steps=3, **kwargs):
    """Step our Muon and torch's Muon from identical weights and gradients."""
    ours = [torch.nn.Parameter(w.clone()) for w in weights]
    ref = [torch.nn.Parameter(w.clone()) for w in weights]
    opt = Muon(ours, **kwargs)
    ref_opt = torch.optim.Muon(ref, **kwargs)

    for _ in range(steps):
        grads = [_grad(*w.shape) for w in weights]
        for p, r, g in zip(ours, ref, grads, strict=True):
            p.grad, r.grad = g.clone(), g.clone()
        opt.step()
        ref_opt.step()
    return ours, ref, opt, ref_opt


def test_batched_newtonschulz_matches_per_matrix():
    torch.manual_seed(0)
    x = torch.randn(4, 48, 32)

    got = muon_mod.zeropower_via_newtonschulz(x, COEFFICIENTS, 5, 1e-7)
    ref = torch.stack(
        [_zeropower_via_newtonschulz(row, COEFFICIENTS, 5, 1e-7) for row in x]
    )

    assert got.shape == ref.shape
    torch.testing.assert_close(got, ref, atol=ATOL, rtol=RTOL)


def test_same_shaped_parameters_take_the_batched_path(monkeypatch):
    calls: list[tuple[int, ...]] = []
    reference = muon_mod.zeropower_via_newtonschulz

    def counting(grad, *args, **kwargs):
        calls.append(tuple(grad.shape))
        return reference(grad, *args, **kwargs)

    monkeypatch.setattr(muon_mod, "zeropower_via_newtonschulz", counting)

    weights = [torch.randn(32, 64) for _ in range(3)]
    _step_pair(weights, steps=1, lr=2e-2, weight_decay=0.1)

    assert calls == [(3, 32, 64)]


@pytest.mark.parametrize("adjust_lr_fn", [None, "match_rms_adamw"])
def test_batched_step_matches_torch_muon(adjust_lr_fn):
    torch.manual_seed(0)
    weights = [torch.randn(32, 64) for _ in range(4)]

    ours, ref, opt, ref_opt = _step_pair(
        weights, lr=2e-2, weight_decay=0.1, adjust_lr_fn=adjust_lr_fn
    )

    for p, r in zip(ours, ref, strict=True):
        torch.testing.assert_close(p, r, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(
            opt.state[p]["momentum_buffer"], ref_opt.state[r]["momentum_buffer"]
        )


def test_mixed_shapes_match_torch_muon():
    """Singleton groups (and mixed shapes) stay on the exact reference path."""
    torch.manual_seed(0)
    weights = [torch.randn(32, 64), torch.randn(16, 48), torch.randn(32, 64)]

    ours, ref, _, _ = _step_pair(
        weights, lr=2e-2, weight_decay=0.1, adjust_lr_fn="match_rms_adamw"
    )

    for p, r in zip(ours, ref, strict=True):
        torch.testing.assert_close(p, r, atol=0, rtol=0)


def test_batched_momentum_matches_reference_over_many_steps():
    """In-place foreach momentum must stay identical to the reference buffers."""
    torch.manual_seed(0)
    weights = [torch.randn(24, 40) for _ in range(5)]

    ours, ref, opt, ref_opt = _step_pair(
        weights,
        steps=5,
        lr=2e-2,
        weight_decay=0.1,
        momentum=0.9,
        nesterov=True,
        adjust_lr_fn="match_rms_adamw",
    )

    for p, r in zip(ours, ref, strict=True):
        torch.testing.assert_close(p, r, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(
            opt.state[p]["momentum_buffer"],
            ref_opt.state[r]["momentum_buffer"],
            atol=0,
            rtol=0,
        )


def test_nesterov_and_momentum_are_preserved():
    torch.manual_seed(0)
    weights = [torch.randn(24, 24) for _ in range(2)]

    ours, ref, _, _ = _step_pair(
        weights,
        lr=2e-2,
        weight_decay=0.1,
        momentum=0.9,
        nesterov=False,
        adjust_lr_fn=None,
    )

    for p, r in zip(ours, ref, strict=True):
        torch.testing.assert_close(p, r, atol=ATOL, rtol=RTOL)
