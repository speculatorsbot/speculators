"""Hidden-state transfers run concurrently in the per-worker thread pool."""

import threading
import time

import torch

from speculators.train import hidden_states_source as source_module
from speculators.train.data_types import DatasetRecord
from speculators.train.hidden_states_source import VllmHiddenStatesSource


class _ConcurrencyTrackingTransfer:
    """A transfer whose loads block so overlap is observable."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self._lock = threading.Lock()

    def setup(self) -> None:
        pass

    def get_generated(self, _params):
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.15)
        with self._lock:
            self.active -= 1
        return {
            "token_ids": torch.tensor([1, 2, 3]),
            "hidden_states": torch.zeros(3, 6, 4),
        }

    def delete(self, _handle: str) -> None:
        pass


def _record(index: int) -> DatasetRecord:
    return DatasetRecord(
        input_ids=torch.tensor([1, 2, 3]),
        loss_mask=torch.ones(3, dtype=torch.bool),
        seq_len=3,
        storage_index=index,
    )


def test_generated_loads_overlap_up_to_max_transfer_workers(monkeypatch):
    async def _fake_generate(*_args, **_kwargs):
        return "handle", {}

    monkeypatch.setattr(
        source_module, "generate_hidden_states_async", _fake_generate
    )

    transfer = _ConcurrencyTrackingTransfer()
    source = VllmHiddenStatesSource(
        transfer=transfer,  # type: ignore[arg-type]
        model="model",
        generation_validation_retries=0,
        max_transfer_workers=4,
    )
    try:
        results = source.get_batch([_record(index) for index in range(8)])
    finally:
        source.close()

    assert len(results) == 8
    assert transfer.peak == 4


def test_default_transfer_workers_allow_a_batch_to_load_at_once():
    from speculators.train.config.schema import DataArgs

    default = DataArgs.model_fields["max_transfer_workers"].default
    assert default >= 8
