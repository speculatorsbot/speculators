"""A worker keeps only a bounded number of hidden-state requests in flight."""

import asyncio

import torch

from speculators.train.data_types import DatasetRecord
from speculators.train.hidden_states_source import (
    _GENERATION_CONCURRENCY,
    VllmHiddenStatesSource,
)


class _NoopTransfer:
    def setup(self) -> None:
        pass

    def get_generated(self, _params):
        return None

    def delete(self, _handle: str) -> None:
        pass


def _record(index: int) -> DatasetRecord:
    return DatasetRecord(
        input_ids=torch.tensor([1, 2, 3]),
        loss_mask=torch.ones(3, dtype=torch.bool),
        seq_len=3,
        storage_index=index,
    )


def test_generation_window_is_bounded():
    source = VllmHiddenStatesSource(
        transfer=_NoopTransfer(),  # type: ignore[arg-type]
        model="model",
        generation_validation_retries=0,
    )
    active = 0
    peak = 0

    async def fake_worker(_client, _record, _executor):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return {"ok": True}

    source._worker = fake_worker  # type: ignore[method-assign]
    try:
        results = source.get_batch([_record(index) for index in range(10)])
    finally:
        source.close()

    assert len(results) == 10
    assert peak == _GENERATION_CONCURRENCY
