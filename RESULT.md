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

## Round 2 - fused Muon elementwise passes (kept)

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

Bench result (kept): step 612.144 -> **598.304 ms** (-13.840 ms).

| stage | round 1 | round 2 | delta |
|---|---:|---:|---:|
| fwd | 121.800 | 122.109 | +0.309 |
| bwd | 215.183 | 213.728 | -1.455 |
| clip | 6.938 | 6.958 | +0.020 |
| opt | 263.653 | 250.488 | **-13.165** |
| fetch | 0.961 | 0.960 | -0.001 |
| h2d | 0.552 | 0.545 | -0.007 |
| queue | 0.263 | 0.265 | +0.002 |
| **step** | **612.144** | **598.304** | **-13.840** |

Peak memory 39700 MB. Equivalence pass (candidate diff 0.321 vs band 1.0);
touched Muon tests pass.

## Round 3 - keep the measured 1024-row Newton-Schulz block height (kept)

Change: round 1 fixed the Gram products at four row blocks, which was the
measured H100 optimum for a 4096-row update (1024 rows per block). The 32B
draft's Muon matrices are 5120 rows after the tall-matrix transpose, so four
blocks widened each block to 1280 rows. Select the block count from the row
count instead, holding the block height at 1024 rows: 5120 rows now uses five
blocks. This keeps the GEMM shapes near the measured optimum and drops the
triangular Gram work from `5/8` to `3/5` of dense while leaving the update
rule, momentum, and loss unchanged. The split still falls back to upstream for
rows below 4096 or rows that do not divide into tile-aligned blocks.

Expected impact: lower `opt_ms`, no change to fwd/bwd, loss, or peak memory.

Extended `tests/unit/train/test_muon.py` with the block-count mapping and a
5120-row case on the split-vs-reference equivalence test.

Bench result (kept): step 598.304 -> **588.861 ms** (-9.443 ms).

| stage | round 2 | round 3 | delta |
|---|---:|---:|---:|
| fwd | 122.109 | 121.401 | -0.708 |
| bwd | 213.728 | 213.559 | -0.169 |
| clip | 6.958 | 6.938 | -0.020 |
| opt | 250.488 | 241.339 | **-9.149** |
| fetch | 0.960 | 0.970 | +0.010 |
| h2d | 0.545 | 0.542 | -0.003 |
| queue | 0.265 | 0.259 | -0.006 |
| **step** | **598.304** | **588.861** | **-9.443** |

Peak memory 39700 MB. Equivalence pass (candidate diff 0.116 vs band 1.0);
touched Muon tests pass. `best_sha` is c8102306.

## Round 4 - final review, no further edit

Re-read the remaining stage budget on the verified tree: `opt_ms` is still the
largest bucket (241.339 ms), but the Newton-Schulz GEMMs now run at roughly
57% of H100 bf16 peak, and the two symmetric Gram products are already at the
measured `3/5`-of-dense block-triangle (the 8-block/512-row split was measured
slower). The remaining `opt` cost is the irreducible full
`gram_update @ ortho_grad` product plus the exact quadratic term, so there is no
further flop reduction that preserves the update bit-for-bit. The other
buckets are the expected transformer forward/backward (`fwd` 121.4,
`bwd` 213.6) and a small `clip` (6.9); `fetch`/`h2d`/`queue` are ~1 ms total.
Applying further unverifiable micro-tuning (buffer reuse, retuned elementwise
tiles) risks a silent aliasing/trajectory change for at most a few ms, so this
round finalizes the round-3 winner rather than gambling the verified tree.

Final: baseline 654.983 ms -> **588.861 ms** (-66.121 ms, ~10.1%), peak memory
39700 MB (below the 40200 MB baseline), equivalence diff 0.116 vs band 1.0.
Local CPU checks (`py_compile`, split-vs-reference equivalence for tile-aligned
shapes) pass on the committed tree.
