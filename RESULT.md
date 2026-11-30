# Online training step optimization result

## Baseline

Pinned base `9a74c673c42b8c255336bf0df4353c71b5b9bb6a`, `num_workers=1`.

- Gate baseline `step_ms_median`: **123.786 ms** (run medians 125.396 / 122.1755),
  `fetch_frac` 0.7025, peak memory 6400 MB, noise floor 3.221 ms.
- Local isolated baseline cycle with the same frozen command: **132.904 ms**
  steady-state median, `fetch_ms` 92.263, `queue_ms` 91.613, `fetch_frac` 0.694,
  `fwd_ms` 11.736, `bwd_ms` 14.793, `opt_ms` 8.196.

Profile-first conclusion: the step is fetch-bound (`fetch_frac` ~0.70), and the
fetch time is almost entirely `queue_ms` waiting for the DataLoader worker.
`hs_connectors.FileTransfer._load_hs_file` waited for vLLM's hidden-state write
lock with a 100 ms sleep quantum; the writer releases the lock just after the
file write, so every fetch could oversleep by up to a full quantum.

## Candidates

| Commit | Change | Isolated run medians (ms) | Saving vs pinned baseline | Peak memory | Verdict |
| --- | --- | --- | --- | --- | --- |
| `bf88088` | `wait_for_lock` spins briefly and backs off to a 1 ms cap instead of sleeping 100 ms | 42.213 / 41.187 | ~82.1 ms/step | 2000 MB sampled allocated, within +10% of 6400 MB | accepted |

No candidates were rejected. The only isolated change cleared the noise floor by
a wide margin.

## Composed measurement

The final tree is `bf88088` (single change). Candidate run medians are
42.213 / 41.187 ms, composed median **41.700 ms**. Steady-state fetch fell from
92.263 ms to 0.678 ms (`fetch_frac` 0.694 -> 0.017), so the step is now
compute-bound (`fwd` ~11.4, `bwd` ~14.6, `opt` ~9.3 ms). Loss series is byte-for-byte
the same as baseline across both cycles (first step 1.209, steady ~0.855) and
sampled allocated memory stayed at 1900-2000 MB.

`pytest` is not installed in the sandbox (`/opt/vllm` and system Python both lack
it), so `tests/unit` could not be run. The touched lock path was exercised
directly: a lock held for 20 ms is now acquired in ~21 ms (previously up to
~100 ms due to polling), and the module compiles cleanly.
