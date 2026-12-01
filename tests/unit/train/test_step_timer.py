"""Tests for the per-step profiler's timing and peak-memory sampling."""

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


class _FakeEvent:
    def __init__(self, timestamp_ms: float):
        self.timestamp_ms = timestamp_ms

    def record(self) -> None:
        pass

    def elapsed_time(self, other: "_FakeEvent") -> float:
        return other.timestamp_ms - self.timestamp_ms


class _FakeCuda:
    """Stands in for ``torch.cuda``: every recorded event is 1 ms later."""

    def __init__(self) -> None:
        self._now_ms = 0.0

    def Event(self, enable_timing: bool = True) -> _FakeEvent:  # noqa: ARG002
        self._now_ms += 1.0
        return _FakeEvent(self._now_ms)


def test_marks_do_not_query_memory(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda *a, **k: True)
    monkeypatch.setattr(_StepTimer, "_cuda_backend", staticmethod(lambda: None))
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
    monkeypatch.setattr(_StepTimer, "_cuda_backend", staticmethod(lambda: None))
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


def test_events_defer_phase_resolution_to_one_sync(monkeypatch):
    syncs: list[int] = []
    monkeypatch.setattr(
        torch.accelerator, "synchronize", lambda *a, **k: syncs.append(1)
    )
    monkeypatch.setattr(torch.accelerator, "is_available", lambda *a, **k: False)
    monkeypatch.setattr(_StepTimer, "_cuda_backend", staticmethod(_FakeCuda))

    timer = _StepTimer(enabled=True)
    timer.reset(True)
    for name in _MARKS:
        timer.mark(name)
    timer.add_microbatch(torch.tensor([[1, 2, -1]]))

    assert syncs == []
    assert timer._microbatch_ms == {}

    profile = timer.profile()
    assert syncs == [1]
    assert profile is not None
    expected = {
        "queue_ms": 1.0,
        "h2d_ms": 1.0,
        "fetch_ms": 3.0,
        "fwd_ms": 1.0,
        "bwd_ms": 1.0,
        "clip_ms": 1.0,
        "opt_ms": 1.0,
        "step_ms": 9.0,
    }
    for key, value in expected.items():
        assert abs(profile[key] - value) < 1e-9, (key, profile[key])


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
