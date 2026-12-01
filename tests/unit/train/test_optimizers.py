from types import SimpleNamespace

import pytest
import torch

from speculators.train.config import TrainConfig
from speculators.train.optimizers import BatchedMuon, build_optimizers


def _model() -> torch.nn.Module:
    """A model with both 2D matrices (Muon) and 1D norms/biases (AdamW)."""
    return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))


def _config(optimizer: str, implementation: str = "fused") -> SimpleNamespace:
    return SimpleNamespace(
        optimizer=optimizer,
        optimizer_implementation=implementation,
        lr=1e-3,
        weight_decay=0.01,
        muon_lr=2e-2,
        muon_momentum=0.95,
        muon_weight_decay=0.01,
        muon_ns_steps=5,
        muon_adjust_lr_fn=None,
    )


@pytest.mark.parametrize(
    ("implementation", "fused"), [("fused", True), ("eager", False)]
)
def test_adamw_follows_implementation(implementation, fused):
    (optimizer,) = build_optimizers(_model(), _config("adamw", implementation))

    assert isinstance(optimizer, torch.optim.AdamW)
    assert all(group["fused"] is fused for group in optimizer.param_groups)


@pytest.mark.parametrize(
    ("implementation", "fused"), [("fused", True), ("eager", False)]
)
def test_muon_adamw_group_follows_implementation(implementation, fused):
    optimizers = build_optimizers(_model(), _config("muon", implementation))

    adamw = [opt for opt in optimizers if isinstance(opt, torch.optim.AdamW)]
    assert adamw, "muon should pair Muon with AdamW for the non-matrix params"
    assert all(group["fused"] is fused for opt in adamw for group in opt.param_groups)


def test_fused_is_the_default():
    assert (
        TrainConfig.resolve(
            ["--verifier-name-or-path", "dummy"]
        ).optimizer.optimizer_implementation
        == "fused"
    )


def test_implementation_comes_from_the_cli():
    cfg = TrainConfig.resolve(
        ["--verifier-name-or-path", "dummy", "--optimizer-implementation", "eager"]
    )
    assert cfg.optimizer.optimizer_implementation == "eager"


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
@pytest.mark.parametrize("implementation", ["fused", "eager"])
def test_step_runs(optimizer, implementation):
    """The fused path rejects unsupported devices/dtypes at ``step``, not init."""
    model = _model()
    optimizers = build_optimizers(model, _config(optimizer, implementation))
    for param in model.parameters():
        param.grad = torch.ones_like(param)

    for opt in optimizers:
        opt.step()


def test_unsupported_optimizer_raises():
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        build_optimizers(_model(), _config("sgd"))


@pytest.mark.parametrize("adjust_lr_fn", [None, "original", "match_rms_adamw"])
def test_batched_muon_matches_single_tensor_muon(adjust_lr_fn):
    """Batching same-shape Newton-Schulz updates must match torch's Muon.

    Covers square matrices, both rectangular orientations (which Newton-Schulz
    transposes internally), and a shape that appears only once.
    """
    torch.manual_seed(0)
    shapes = [(8, 8), (8, 8), (4, 8), (8, 4), (3, 5), (16, 4)]
    reference = [torch.nn.Parameter(torch.randn(*shape)) for shape in shapes]
    batched = [torch.nn.Parameter(p.detach().clone()) for p in reference]
    kwargs = {
        "lr": 0.02,
        "momentum": 0.95,
        "weight_decay": 0.1,
        "ns_steps": 5,
        "adjust_lr_fn": adjust_lr_fn,
    }
    reference_opt = torch.optim.Muon(reference, **kwargs)
    batched_opt = BatchedMuon(batched, **kwargs)

    for _ in range(3):
        grads = [torch.randn_like(p) for p in reference]
        for param, grad in zip(reference, grads, strict=True):
            param.grad = grad.clone()
        for param, grad in zip(batched, grads, strict=True):
            param.grad = grad.clone()
        reference_opt.step()
        batched_opt.step()

        for ref_param, batched_param in zip(reference, batched, strict=True):
            torch.testing.assert_close(
                batched_param, ref_param, rtol=1e-4, atol=1e-5
            )


def test_muon_uses_batched_implementation():
    optimizers = build_optimizers(_model(), _config("muon"))
    assert any(isinstance(opt, BatchedMuon) for opt in optimizers)
