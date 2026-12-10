"""On-demand generation gets more loader workers than the CPU-bound path."""

from speculators.train.dataloader import _effective_num_workers


def test_generation_doubles_workers_with_a_cap():
    assert _effective_num_workers(8, generate=True) == 16
    assert _effective_num_workers(32, generate=True) == 32


def test_offline_or_workerless_paths_keep_the_requested_count():
    assert _effective_num_workers(8, generate=False) == 8
    assert _effective_num_workers(0, generate=True) == 0
