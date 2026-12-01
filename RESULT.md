# Online training step optimization

Workload: `dspark` drafter for `Qwen/Qwen3-8B`, 3 draft layers, block size 8,
draft vocab 8192, Markov rank 256, `total_seq_len=512`, `max_anchors=3072`,
optimizer `muon` (schema default), 40 logged steps.

## Baseline stage breakdown

| stage | ms | share |
|---|---:|---:|
| step | 340.15 | 100% |
| opt | 141.81 | 41.7% |
| bwd | 119.09 | 35.0% |
| fwd | 71.00 | 20.9% |
| clip | 3.15 | 0.9% |
| fetch | 0.83 | 0.2% |
| h2d | 0.52 | 0.2% |
| queue | 0.20 | 0.1% |

Baseline median 340.15 ms, noise floor 10.47 ms, peak memory 22000 MB.

## Round 1 - cap the anchor budget at the sequence length

`prepare_backbone_inputs` always materialized `max_anchors * block_size` draft
slots (3072 * 8 = 24576) even though a packed 512-token sequence can contain at
most `total_seq_len - block_size` valid anchors. `select_anchors` already marks
the surplus slots invalid and zeros their loss mask, so the padded blocks only
burn forward/backward compute. Capping `max_anchors` to `total_seq_len` does not
change the sampled anchors (`k = min(num_anchors, num_valid)` is unchanged when
the cap is at least the number of valid positions), leaves all valid attention
rows bit-for-bit the same, and drops the unused slots.

Expected impact: fwd and bwd shrink ~6x (24576 -> 4096 tokens); opt is
unchanged, so expected step ~175 ms if the model compute dominates fwd/bwd.

Test added: `tests/unit/models/test_dflash_targets.py::test_anchor_budget_is_capped_to_sequence_length`
checks the cap and that the sampled anchor prefix matches the uncapped
`select_anchors` reference.

Bench result: pending.
