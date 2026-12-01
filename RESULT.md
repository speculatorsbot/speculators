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

Bench result: kept. Step 340.15 -> 194.47 ms (noise floor 10.47 ms).
fwd 71.00 -> 15.35, bwd 119.09 -> 26.78, opt unchanged at 144.49, clip
3.15 -> 3.26. Peak memory 22000 -> 11100 MB. Loss equivalence passed.

## Round 2 - block-triangular Muon Newton-Schulz Gram products

After round 1, `opt` is 74% of the step (144.49 ms). Muon's Newton-Schulz
iteration runs two symmetric GEMMs per step, `A = X @ X.T` and
`B = b*A + c*A@A`, but `torch.mm` has no symmetric-output path. Add
`speculators.train.muon.Muon`, which computes only the upper block-triangle of
those two products (four row blocks) and mirrors the lower half in one Triton
launch. The third GEMM (`X = a*X + B@X`) and every parameter/momentum update are
unchanged, so the optimizer update stays equivalent to `torch.optim.Muon`.
Falls back to the reference iteration for matrices below the measured 4096-row
crossover, unaligned shapes, DTensors, and CUDA without Triton.

Expected impact: reduce the two symmetric Gram GEMMs' FLOPs; opt should drop
roughly 15-20% for the 4096/12288-row draft matrices.

Tests: `tests/unit/train/test_muon.py` covers split-vs-reference equivalence,
the fallback paths, no-Triton import, path selection at the crossover, and
step/state equality with `torch.optim.Muon`.

Bench result: kept. Step 194.47 -> 156.03 ms against the 340.15 ms
baseline. opt 144.49 -> 110.64, bwd 26.78 -> 23.54, fwd 15.35 -> 13.13,
clip 3.26 -> 3.13. Peak memory unchanged at 11100 MB. Loss equivalence passed
and the Muon tests passed on the GPU pod.

## Round 3 - fuse Muon's momentum and weight-update passes

After round 2, `opt` is still 71% of the step (110.64 ms). Around the
Newton-Schulz matmuls, each matrix's elementwise work is five full-tensor
passes over fp32 state: the momentum lerp, the Nesterov lerp, the bf16 cast of
the iteration input, the decoupled weight decay, and the update add. At this
draft's sizes that is mostly memory traffic.

Run the elementwise halves as two Triton kernels: momentum lerp + Nesterov lerp
+ bf16 cast in one, and decay + update add in the other (2D-tiled so a
transposed Newton-Schulz output still reads coalesced). The arithmetic follows
torch's lerp/mul/add kernels so the parameters and momentum buffers are bitwise
equal to `torch.optim.Muon`. The fused path only takes contiguous fp32 plain
Tensors of at least 4M elements on CUDA, so DTensors, CPU, other dtypes, and
launch-bound small matrices keep the eager passes.

Expected impact: remove roughly four full-tensor passes per matrix; opt should
drop by the measured memory-traffic share, with fwd/bwd unchanged.

Tests: `test_fused_step_is_bit_identical_to_torch_muon_on_cuda` covers square,
wide, tall, and ragged shapes with and without Nesterov;
`test_the_size_bound_picks_the_path` pins the 4M-element gate; the no-Triton
import test also checks the new kernels stay optional.

Bench result: kept. Step 156.03 -> 126.35 ms against the 340.15 ms baseline.
opt 110.64 -> 86.77, bwd 23.54 -> 20.53, fwd 13.13 -> 11.77, clip 3.13 -> 3.10.
Peak memory unchanged at 11100 MB. Loss equivalence passed (candidate diff
0.218 inside the 1.0 band, 40 steps) and the Muon tests passed on the GPU pod.

## Round 4 - finalize the verified winner

After round 3 the optimizer's Newton-Schulz matmuls are compute-bound: the
remaining `opt` time is ~55% of H100 bf16 peak for the mixed 4096-row and
4096x12288 matrices, and the elementwise passes are already fused. Further
reductions would need to change the iteration's arithmetic (e.g. rebuilding the
next Gram from the previous one) rather than reorder it bitwise, which would
break the exact-equivalence contract and the strict step-equality tests.

No new edit was made this round. HEAD is the round-3 commit with
`step_ms_median=126.35`, kept by the bench.

Final: 340.15 -> 126.35 ms step (2.69x, 213.8 ms saved, noise floor 10.47 ms).
Stage totals vs baseline: opt 141.81 -> 86.77, bwd 119.09 -> 20.53, fwd
71.00 -> 11.77, clip 3.15 -> 3.10. Peak memory 22000 -> 11100 MB.
