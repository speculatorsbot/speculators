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

**Bench result:** pending.
