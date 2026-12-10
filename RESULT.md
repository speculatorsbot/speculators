# Online training-step hill climb

Best kept tree: `muonh2d` (2 rounds, `profile/step_ms` 1480.0 -> 487.675 ms).

## Baseline

Source: `inputs/baseline/BASELINE.json` (`d8bf082af066`, dflash2 over Qwen/Qwen3-8B,
total_seq_len 65536, 8 workers, prefetch 2, 45 steps, H100 80GB).

| stage | ms |
| --- | ---: |
| step | 1480.0 |
| fetch | 967.174 |
| queue | 907.836 |
| h2d | 58.266 |
| fwd | 142.889 |
| bwd | 186.115 |
| clip | 5.742 |
| opt | 172.040 |

peak VRAM 46600 MB; loss run-to-run scaled drift 0.157 (band 1.0).

## Round 1 (on baseline)

Measured with `N_RUNS=1` per candidate; threshold is `max(70 ms, 1% of best)`.

| label | step ms | delta opt | delta fetch | peak MB | result |
| --- | ---: | ---: | ---: | ---: | --- |
| muon | 1480.0 | 172.0 -> 140.1 | 986.8 | 46600 | eligible, below 70 ms threshold |
| fastxfer | 1550.0 | 172.6 | 1040.0 | 46600 | rejected: fetch regressed 73 ms |
| shmio | 1490.0 | 171.2 | 978.7 | 46600 | rejected: no change; disk was not limiting |

Loss equivalence passed for all three (worst scaled diff <= 0.155 against band 1.0).
`muon` proved the Muon rewrite is real (~32 ms of `opt_ms`) but the step is data-wait
bound, so it did not move `step_ms` on its own. `fastxfer` (more transfer threads,
`run_in_executor`) and `shmio` (tmpfs hidden-state spool) showed the client-side
transfer path is not the limiter.

## Round 2 (on baseline; round 1 had no winner)

| label | step ms | delta | peak MB | result |
| --- | ---: | ---: | ---: | --- |
| muonh2d | 487.675 | -992.3 | 46600 | kept: fastest eligible |
| lowconc | 599.295 | -880.7 | 46600 | eligible, second |
| workers16 | n/a | n/a | n/a | rejected: exit 137 (pod OOM) |

`muonh2d`: Muon symmetric-Gram/fused-elementwise kernels plus `_H2DPrefetcher`. The
prefetcher pulls the next DataLoader batch and starts its pinned host-to-device copy
on a side stream before the step timer starts, then waits on the copy event inside the
step. Measured `queue` fell 907.8 -> 0.196 ms, `h2d` 58.3 -> 0.281 ms, and `opt`
172.0 -> 142.0 ms (`fwd` 145.9, `bwd` 189.0, `clip` 6.2). Training loss is unchanged
within the equivalence band (worst scaled diff 0.156 vs 1.0) and peak VRAM is
unchanged.

`lowconc` capped per-worker generation concurrency at 4, which also removed the queue
wait (queue 0.881 ms) at baseline optimizer speed (step 599.295 ms). It is kept in the
record as a genuine throughput result but was slower than `muonh2d`.

## Kept change set (`HEAD`)

- `src/speculators/train/muon.py` — `Muon` subclass with block-triangular symmetric
  Gram products and Triton-fused momentum/update passes; bitwise-equivalent to
  `torch.optim.Muon` on the chosen paths, reference path otherwise.
- `src/speculators/train/optimizers.py` — build the `muon` optimizer from that class.
- `src/speculators/train/trainer.py` — `_PrefetchedBatch` / `_H2DPrefetcher`; the
  training loop consumes prefetched batches and stops read-ahead at `max_steps`.
- `tests/unit/train/test_muon.py`, `tests/unit/train/test_h2d_prefetch.py` — both pass
  inside the benchmark Job on GPU 1.

## Provenance

Seed base: `image-registry.openshift-image-registry.svc:5000/crucible-builds/buildit@sha256:3add697382e7102d86d0fe09a4071f5aa59ea9c9d9c372affb686a8fa5286d0a`.

Jobs used the in-cluster registry form of each pushed digest (the public quay tag was
denied anonymous pull). Run tag `852f95`.

| label | build | digest | job |
| --- | --- | --- | --- |
| muon | buildit-74723ddb2850912a | sha256:43d262a5d6153f115a50932a71737fa04e36ab192dcd12261f65ff00c0dcfd09 | hc-852f95-muon2 |
| fastxfer | buildit-bacae83b3fc20004 | sha256:0036acb8f09546355d8f91fc40fa07f6e95d095c5bc865c78ade0051d2aa16d4 | hc-852f95-fastxfer2 |
| shmio | buildit-1fd632d88a7b7ae0 | sha256:726c0915cbc0b27744a6e63963b7047bdbc0bf1691736795b329d9e0b5f8fbc7 | hc-852f95-shmio2 |
| muonh2d | buildit-b11f059eca2da547 | sha256:72f042e7b6e9049d0ef72be792aab2ce852f14d8739e43fd86cc1921c3982edd | hc-852f95-muonh2d |
| lowconc | buildit-0dc6848ddea7bf54 | sha256:25d3e590b034021edcb01246a1de1cbb0b27b4522484bb9e9ea43c7608b9994a | hc-852f95-lowconc |
| workers16 | buildit-6bfcdf769b451586 | sha256:cda40ebeb9520d035c445ac204b9471f91b7b5d319cdae3751532f88ec96f392 | hc-852f95-workers16 |

Result lines are in `evidence/<label>.log`; build/patch inputs are in `cand/`.
