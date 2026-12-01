"""Tests for the per-step profiler's peak-memory sampling."""

import torch

from speculators.train.trainer import _StepTimer

_MARKS = (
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
)


def test_marks_do_not_query_memory(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda *a, **k: True)
    monkeypatch.setattr(
        torch.accelerator,
        "reset_peak_memory_stats",
        lambda *a, **k: calls.append("reset"),
    )
    monkeypatch.setattr(
        torch.accelerator,
        "max_memory_allocated",
        lambda *a, **k: calls.append("peak") or 0,
    )

    timer = _StepTimer(enabled=True)
    timer.reset(True)
    assert calls == ["reset"]

    for name in _MARKS:
        timer.mark(name)
    assert calls == ["reset"]
    assert timer._memory == {}


def test_record_peak_samples_once_per_step(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda *a, **k: True)
    monkeypatch.setattr(
        torch.accelerator, "reset_peak_memory_stats", lambda *a, **k: None
    )
    monkeypatch.setattr(
        torch.accelerator,
        "max_memory_allocated",
        lambda *a, **k: calls.append("peak") or 123 * 1024**2,
    )

    timer = _StepTimer(enabled=True)
    timer.reset(True)
    for name in _MARKS:
        timer.mark(name)
    timer.record_peak("opt")

    assert calls == ["peak"]
    assert timer._memory == {"opt": 123.0}

    timer.add_microbatch(torch.tensor([[1, 2, -1]]))
    profile = timer.profile()
    assert profile is not None
    assert profile["memory_mb"] == {"opt": 123.0}


def test_disabled_timer_skips_memory(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(
        torch.accelerator,
        "reset_peak_memory_stats",
        lambda *a, **k: calls.append("reset"),
    )
    monkeypatch.setattr(
        torch.accelerator,
        "max_memory_allocated",
        lambda *a, **k: calls.append("peak") or 0,
    )

    timer = _StepTimer(enabled=False)
    timer.reset(False)
    timer.mark("start")
    timer.record_peak("opt")

    assert calls == []
    assert timer._memory == {}
    assert timer.profile() is None
