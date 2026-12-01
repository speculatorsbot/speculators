# Online training step optimization

## Baseline (round 0)

From `inputs/baseline/BASELINE.json`:

| stage | median ms |
|---|---:|
| step | 37.8505 |
| fwd | 11.274 |
| bwd | 14.653 |
| opt | 6.806 |
| clip | 0.766 |
| fetch | 0.544 |
| h2d | 0.230 |
| queue | 0.194 |

- `fetch_frac` 0.0144, so data loading is not the bottleneck.
- `noise_floor` 0.175 ms; run medians 37.8505 / 37.8915 / 37.716.
- Peak allocated memory 6400 MB.
- Workload: dspark, Qwen3-0.6B, seq len 512, block size 8, `max_anchors=3072`.

## Round 1 — cap synthetic anchor blocks by sequence length

**Hypothesis.** `prepare_backbone_inputs` always allocates
`max_anchors * block_size` synthetic query blocks. With `max_anchors=3072`
and `total_seq_len=512`, every step runs the backbone and loss over
512 + 24576 = 25088 tokens even though `select_anchors` clears the final
`block_size` positions, so at most `512 - 8 = 504` anchors can be valid and
the rest are masked-off padding. Cap the anchor count at
`total_seq_len - block_size`. Valid anchors are unchanged (the `randperm`
depends only on the number of valid positions), padded rows never enter the
loss, and each anchor block only attends within its own block, so the change
is exact. This should cut both `fwd_ms` and `bwd_ms`; `opt_ms` is unchanged.

**Changes.** `src/speculators/models/dflash/utils.py` adds
`resolve_num_anchors`; `src/speculators/models/dflash/core.py` applies it in
`prepare_backbone_inputs` before building the mask/layout. Unit test added in
`tests/unit/models/test_dflash_utils.py`.

**Local checks.** `py_compile` on the three touched files; helper boundary
cases pass under `/opt/vllm/bin/python`.

**Bench result.** Kept. `step_ms_median` 19.948 ms (-17.902 vs baseline).
`fwd` 3.411 ms, `bwd` 4.726 ms, `opt` 6.856 ms, `clip` 0.758 ms,
`fetch` 0.535 ms. Peak memory 2440 MB. Loss equivalence exact (candidate
diff 0.0); pytest passed.

## Round 2 — sample peak memory once per step instead of every mark

**Hypothesis.** The measured `step_ms` is consistently ~3.7 ms larger than
the sum of its stages, and the gap is identical in baseline (3.81 ms) and
round 1 (3.66 ms), so it is per-step accounting overhead rather than compute.
`_StepTimer.mark` calls `torch.accelerator.memory_allocated()` at every one
of its 10 marks. That API calls `torch.cuda.memory_stats()`, which builds,
flattens and sorts a large allocator-stats `OrderedDict` on every call. Nine
of those calls land inside the measured step (the ten mark names:
start, fetch_start, queue, pre_h2d, fetch, fwd, backward, pre_clip, bwd,
opt). Replace them with one `max_memory_allocated()` read per optimizer
update, after the final `opt` mark; reset the peak window at the start of
the update. This keeps a real peak-allocation number for the memory
guardrail (one cheap read instead of ten expensive ones) and does not touch
any training math, so loss is bit-identical.

**Changes.** `src/speculators/train/trainer.py`: `mark` now only
synchronizes and timestamps; new `reset` peak window, `_peak_memory_mb` and
`record_peak` helpers; `train_epoch` records the step peak after
`mark("opt")`. Unit tests in `tests/unit/train/test_step_timer.py`.

**Local checks.** `py_compile` on both touched files; timer behavior
exercised under `/opt/vllm/bin/python` (marks do not query memory, one peak
read per step, disabled timer is a no-op).

**Bench result.** Kept. `step_ms_median` 17.090 ms (-2.858 vs round 1).
`fwd` 3.349 ms, `bwd` 4.609 ms, `opt` 6.626 ms, `clip` 0.704 ms,
`fetch` 0.198 ms. Peak memory 2500 MB. Loss equivalence exact; pytest passed.

## Round 3 — batch Muon Newton-Schulz across same-shape matrices

**Hypothesis.** With the forward/backward and timer overhead reduced, `opt_ms`
(6.626 ms) is now the largest stage. The workload uses the default Muon
optimizer (the train command does not pass `--optimizer`), and
`torch.optim.Muon` runs Newton-Schulz one matrix at a time: each matrix is a
chain of small bf16 GEMMs, so the H100 is launch-bound and underutilized.
Stack parameters that share a Newton-Schulz orientation, run the identical
quintic polynomial with `bmm`/`baddbmm`, then scatter the updates back.
Momentum, Nesterov combination, decoupled weight decay, and the per-shape LR
adjustment are unchanged, so the update is mathematically equivalent. This
should cut `opt_ms`; `fwd`/`bwd` are untouched.

**Changes.** `src/speculators/train/optimizers.py` adds `BatchedMuon`
(subclass of `torch.optim.Muon`, so checkpoint state and type checks are
unchanged) and `_adjust_muon_lr`; `build_optimizers` uses it for the Muon
group. Test added in `tests/unit/train/test_optimizers.py` comparing three
optimizer steps against `torch.optim.Muon` for square, both rectangular
orientations, and a singleton shape (bit-identical on CPU).

**Local checks.** `py_compile` on both touched files; equivalence exercised
for all three `adjust_lr_fn` values under `/opt/vllm/bin/python`; optimizer
build/step smoke tests pass.

**Bench result.** Pending.
