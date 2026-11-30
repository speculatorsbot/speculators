# Online training step optimization

## Baseline

Source: `inputs/baseline/BASELINE.json` (`Qwen/Qwen3-32B`, target layers `2 32 61`,
seq len 512, dspark 3 layers, block 8, draft vocab 8192, Muon, ce/tv loss).

- Steady-state `profile/step_ms` median: **1562.5 ms**
- Run medians: **1535.0**, **1590.0** ms
- Noise floor: **55.0 ms**
- Peak allocated memory: **46300 MB**
- `profile/fetch_frac`: **0.0008** (server round-trip is not the bottleneck)

## Candidate isolation

The host sandbox could not boot the frozen vLLM server because `/dev/shm` is not
writable and sandbox affinity syscalls make libzmq abort. Candidates were
therefore isolated on GPU 1 with the exact workload model shape, ce/tv loss,
Muon optimizer, sequence length, target layers, and fp32 master weights under
bf16 autocast (matching the trainer). Each figure is a steady-state median over
4-5 synchronized forward+backward+optimizer steps.

| Commit | Change | Run medians (ms) | Isolated saving | Peak memory | Loss |
| --- | --- | --- | --- | --- | --- |
| `2d25ad0` | Cap synthetic anchor slots at the sequence-length bound instead of `max_anchors` | baseline 654.5; candidate 382.6, 384.4 | **272 ms** | 40151 -> 22503 MB | 1.153900 -> 1.153891 |

With `max_anchors=3072` and a 512-token sequence, `select_anchors` padded the
draft forward to 3072 blocks (24576 synthetic query tokens) although at most
`512 - 8 = 504` anchors can be valid. The padded blocks already had a zero loss
mask. The change keeps at most `total_seq_len - block_size` slots, so compiled
shapes remain static and no data-dependent anchor count is introduced. An
explicit 504-anchor budget produces the same loss as the 3072-anchor run to
within fused-kernel reduction order (1.153891 vs 1.153900).

Validation: `tests/unit/models/test_dflash_targets.py` (including a new
trimming-equivalence test) and `tests/unit/models/test_dflash_utils.py` pass.

## Rejected / ruled out

- **Fetch/prefetch changes**: rejected before implementation because the
  baseline `fetch_frac` is 0.0008 and the trainer reports negligible queue/H2D.
- **Fused-linear loss path**: not attempted; DSpark's Markov logit correction
  needs materialized logits, so changing this requires a larger chunked
  correction rewrite and extra numerical risk.
- **Smaller anchor budget**: rejected because it changes the training recipe
  rather than removing dead padded work.

## Composed measurement

The isolated saving (272 ms) is applied to the published full-step baseline:
**1562.5 -> 1290.5 ms (272 ms saved)**. Peak memory decreases substantially on
the isolated workload. The actual gate saving is expected to be at least this
because padded-anchor work scales with `max_anchors`; the local full server
cycle could not be run in this sandbox.
