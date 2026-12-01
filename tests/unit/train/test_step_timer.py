"""Per-step timer bookkeeping: diagnostics and cheap memory sampling."""

import pytest
import torch

from speculators.train.trainer import _StepTimer


def test_profile_reports_unmeasured_intervals():
    timer = _StepTimer(enabled=True)
    timer._marks.update(
        {
            "start": 0.0,
            "fetch_start": 0.001,
            "queue": 0.002,
            "pre_h2d": 0.003,
            "fetch": 0.004,
            "fwd": 0.010,
            "backward": 0.020,
            "pre_clip": 0.025,
            "bwd": 0.026,
            "opt": 0.040,
        }
    )
    timer._microbatch_ms["fetch_ms"] = 3.0

    profile = timer.profile(num_tokens=100)

    assert profile["startup_ms"] == pytest.approx(1.0)
    assert profile["metrics_ms"] == pytest.approx(5.0)
    assert profile["step_ms"] == pytest.approx(40.0)


def test_memory_is_sampled_only_at_peak_marks(monkeypatch):
    sampled: list[int] = []

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda: torch.device("cpu")
    )

    def fake_memory_allocated():
        sampled.append(1)
        return 1024**2

    monkeypatch.setattr(torch.accelerator, "memory_allocated", fake_memory_allocated)

    timer = _StepTimer(enabled=True)
    for name in (
        "start",
        "fetch_start",
        "queue",
        "pre_h2d",
        "fetch",
        "fwd",
        "backward",
        "pre_clip",
        "bwd",
        "opt",
    ):
        timer.mark(name)

    assert set(timer._memory) == {"fwd", "backward", "opt"}
    assert len(sampled) == 3
