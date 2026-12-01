# Online training step optimization

## Baseline (workload `9a74c673c42b|dspark|Qwen/Qwen3-0.6B|512|12|2`)

- `step_ms_median`: **37.876 ms** (run medians 37.966 / 37.787, noise floor 0.179)
- peak allocated memory: **6400 MB**
- fetch fraction: 0.0152, 40 logged steps, 12 workers
- Stage breakdown (median ms):

| stage | ms |
| --- | ---: |
| fwd | 11.251 |
| bwd | 14.668 |
| opt | 6.760 |
| clip | 0.768 |
| fetch | 0.558 |
| h2d | 0.234 |
| queue | 0.206 |
| step | 37.877 |

Forward + backward (25.9 ms, ~68%) dominate; optimizer is the next bucket.

## Round 1 - cap anchor padding at sequence length

**Hypothesis.** `select_anchors` always returns `max_anchors` entries, and
`prepare_backbone_inputs` sizes the draft block tensors from that budget. The
frozen workload passes `--max-anchors 3072` with `total_seq_len=512`, so the
backbone runs over `3072 * 8 = 24576` query slots and the fused loss streams the
same number of rows, even though only `~504` anchors (and `~4032` slots) are
backed by real tokens. The remaining slots are fully masked padding.

`min(max_anchors, total_seq_len)` caps the budget at one anchor per source
token. For this workload that is `512` instead of `3072`, removing ~83% of the
padded blocks. Anchors are selected by the same `randperm` over the same valid
index set and sorted; the surviving prefix of blocks is identical, so the loss
and gradients are mathematically unchanged (padded blocks contribute exactly
zero). Keeping the budget a function of `total_seq_len` (not the per-batch valid
count) keeps tensor shapes static across batches for `torch.compile`.

Expected impact: large `fwd_ms`/`bwd_ms` reduction, some `opt_ms` unchanged;
peak memory should fall (smaller logits/loss tiles).

**Files:** `src/speculators/models/dflash/core.py`, `tests/unit/models/test_dflash_targets.py`

**Local checks:** `py_compile` on modified files; verified on a CPU tiny model
that `max_anchors=32` and `max_anchors=1024` now produce identical anchor
layouts (`32` blocks, `128` slots, `112` valid) and that shapes stay static.

**Bench result:** kept. `step_ms_median` 19.795 ms (from 37.876), `fwd_ms`
11.251 -> 3.365, `bwd_ms` 14.668 -> 4.480, `opt_ms` 6.760 -> 6.807, peak
memory 6400 -> 2430 MB. Loss equivalence passed (candidate diff 0.113 against
band 1.0). `best_sha` = `612bd21`.

## Round 2 - batch Muon's Newton-Schulz GEMMs across same-shaped matrices

**Hypothesis.** With forward/backward padded work removed, `opt_ms` (6.807 ms)
is the largest stage. The default optimizer is `muon`, whose step orthogonalizes
one 2D parameter at a time: the 3-layer Qwen3-0.6B draft has groups of repeated
shapes (Q/K/V/O, gate/up/down), so each Newton-Schulz iteration issues dozens of
small GEMMs and the step is launch-bound. Stack parameters that share a shape,
dtype, and device and run each Newton-Schulz iteration as a batched GEMM, while
keeping per-matrix norm, momentum buffer, LR adjustment, and weight decay.
Groups of one, DTensors, and mixed dtypes keep the exact reference path.

This is the same update the reference computes per matrix; only the batching of
the independent GEMMs changes.

**Files:** `src/speculators/train/muon.py` (new), `src/speculators/train/optimizers.py`,
`tests/unit/train/test_muon_batched.py` (new)

**Local checks:** `py_compile` on modified files. On CPU, batched
Newton-Schulz is bitwise identical to per-matrix reference at `[4, 48, 32]`,
and the full batched `Muon` step is bitwise identical to `torch.optim.Muon`
over 3 steps for same-shape groups, mixed shapes, nesterov on/off, and both LR
adjustment modes. `build_optimizers` returns the batched class with the
expected per-shape groups.

**Bench result:** pending.


## Round 3 - sample allocator stats only at peak phases

**Hypothesis.** Round 2 left a roughly constant ~3.6 ms unaccounted between
`step_ms` and the sum of the reported stages, independent of workload size
(baseline 3.87 ms, round 1 3.81 ms, round 2 3.62 ms). The timer calls
`torch.accelerator.memory_allocated()` at every mark; that function builds,
flattens, and sorts the allocator's full stats dict each time. Each mark's
stats call lands in the interval after it, so this CPU cost is spread over the
whole step and contributes to the unmeasured gaps. Only the maximum resident
set matters for the guardrail, so sample allocator stats at the phases where
peak allocation can occur: `fwd`, `backward`, and `opt` (3 calls instead of 10).

The change also adds zero-cost `startup_ms` (`start` -> `fetch_start`) and
`metrics_ms` (`backward` -> `pre_clip`) diagnostics to the profile, so the next
round can see the remaining unaccounted intervals directly in `BENCH.json`
instead of inferring them from `step_ms` minus the stage sum.

**Files:** `src/speculators/train/trainer.py`, `tests/unit/train/test_step_timer.py` (new)

**Local checks:** `py_compile` on modified files; ran the new timer checks
without pytest (not installed in `/opt/vllm`): profile diagnostics are exact and
memory is sampled only at `fwd`/`backward`/`opt`.

**Bench result:** pending.

## Round 4 - drive batched Muon from in-place foreach state updates

**Hypothesis.** After round 3 the step is 17.165 ms with `opt_ms` still the
largest stage (5.369 ms), ahead of `bwd_ms` 4.650 and `fwd_ms` 3.220. The
batched Muon update still paid per-parameter launches: it stacked both the
gradients and the momentum buffers, lerped the stacked copy, then copied every
momentum row back and issued a separate `mul_` + `add_` for each parameter.
For the draft's same-shaped groups (Q/K/V/O, gate/up/down) that is dozens of
small kernels per step.

Update the momentum state buffers in place with `torch._foreach_lerp_`, build
the Nesterov update with `torch._foreach_lerp`, keep the single stacked tensor
Newton-Schulz needs, and apply weight decay / the update with
`torch._foreach_mul_` + `torch._foreach_add_` over the unbound rows. The math
per matrix is unchanged; only the number of launches and the momentum
copy-back disappear.

**Files:** `src/speculators/train/muon.py`, `tests/unit/train/test_muon_batched.py`

**Local checks:** `py_compile` on modified files. On CPU the new batched step is
bitwise identical to `torch.optim.Muon` over 5 steps for a 5-matrix same-shape
group (params and momentum buffers, max diff 0.0) and for mixed shapes. Added a
5-step Nesterov momentum-buffer equivalence test; all Muon tests pass under a
local no-pytest runner (`/opt/vllm` has no pytest).

**Expected impact:** reduce `opt_ms` by removing per-parameter launch overhead;
no expected change to `fwd`/`bwd`, memory, or loss trajectory.

**Bench result:** pending (final round; `select_best` falls back to round 3 if
this does not beat `best_sha`).
