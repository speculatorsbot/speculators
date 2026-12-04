# Online training-step optimization

Workload: `Qwen/Qwen3-32B`, dspark, 3 layers, block 8, draft vocab 8192,
Markov rank 256, loss `{"ce": 0.1, "tv": 0.9}`, 50 samples, seq len 512,
AdamW/Muon default (Muon), 4 workers. Score is median-of-medians
`profile/step_ms`; noise floor 2.335 ms; peak-memory guard +10% over 40200 MB.

## Baseline (df58b743)

| stage | ms |
|---|---:|
| fwd | 121.368 |
| bwd | 216.308 |
| clip | 6.942 |
| opt | 305.840 |
| fetch | 0.936 |
| h2d | 0.547 |
| queue | 0.253 |
| **step** | **654.983** |

Run medians: 653.497 / 655.833 / 654.983 ms. Peak memory 40200 MB.
The optimizer is the largest bucket: Muon runs a 5-step Newton-Schulz
orthogonalization (dense GEMMs) for every 2D draft weight each step.

## Round 1 - symmetric Newton-Schulz Gram products (kept)

Change: use a `speculators.train.muon.Muon` implementation whose
Newton-Schulz iteration computes only the upper block-triangle of the two
symmetric Gram products (`X @ X.T`, `b*A + c*A@A`) and mirrors it, instead of
dense GEMMs. Falls back to `torch.optim._muon` for DTensors, small/misaligned
matrices (short side < 4096), and CUDA without Triton. Update rule, momentum,
weight decay, LR adjustment, and state layout are unchanged, so the update is
bit-equivalent to upstream Muon.

Added `tests/unit/train/test_muon.py` covering split-vs-reference equivalence,
fallback selection, and step equivalence with `torch.optim.Muon`.

Bench result (kept): step 654.983 -> **612.144 ms** (-42.839 ms).

| stage | baseline | round 1 | delta |
|---|---:|---:|---:|
| fwd | 121.368 | 121.800 | +0.432 |
| bwd | 216.308 | 215.183 | -1.125 |
| clip | 6.942 | 6.938 | -0.004 |
| opt | 305.840 | 263.653 | **-42.187** |
| fetch | 0.936 | 0.961 | +0.025 |
| h2d | 0.547 | 0.552 | +0.005 |
| queue | 0.253 | 0.263 | +0.010 |
| **step** | **654.983** | **612.144** | **-42.839** |

Peak memory 39700 MB. Equivalence pass (candidate diff 0.214 vs band 1.0);
touched Muon tests pass.

## Round 2 - fused Muon elementwise passes (pending bench)

Change: around the Newton-Schulz GEMMs, fuse the five full-tensor fp32 passes
(momentum lerp, Nesterov lerp, bf16 cast, decoupled weight decay, update add)
into two Triton kernels: one momentum/Nesterov/cast kernel and one tiled 2D
decay/update kernel that handles a transposed Newton-Schulz output without
strided reads. The arithmetic mirrors torch's kernels, so parameters and
momentum buffers stay bitwise equal to `torch.optim.Muon`; the fused path is
used only above 4M elements (below that the Triton launch cost exceeds the
saved ATen launches) and falls back to eager for DTensors, CPU, non-fp32, or
non-contiguous tensors.

Expected impact: lower `opt_ms`, no change to fwd/bwd, loss, or peak memory.

Extended `tests/unit/train/test_muon.py` with bit-identity tests for the fused
path across square/wide/tall/ragged shapes, with and without Nesterov, plus a
path-selection test for the 4M-element bound.

Bench result: pending.
