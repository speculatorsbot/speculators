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

## Round 1 - symmetric Newton-Schulz Gram products (pending bench)

Change: use a `speculators.train.muon.Muon` implementation whose
Newton-Schulz iteration computes only the upper block-triangle of the two
symmetric Gram products (`X @ X.T`, `b*A + c*A@A`) and mirrors it, instead of
dense GEMMs. Falls back to `torch.optim._muon` for DTensors, small/misaligned
matrices (short side < 4096), and CUDA without Triton. Update rule, momentum,
weight decay, LR adjustment, and state layout are unchanged, so the update is
bit-equivalent to upstream Muon.

Expected impact: lower `opt_ms`, no change to fwd/bwd, loss, or peak memory.

Added `tests/unit/train/test_muon.py` covering split-vs-reference equivalence,
fallback selection, and step equivalence with `torch.optim.Muon`.

Bench result: pending.
