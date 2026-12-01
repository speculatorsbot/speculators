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

**Bench result.** Pending.
