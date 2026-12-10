#!/usr/bin/env python3
"""Hill-climb bookkeeping for parallel buildit layer overlays + Kueue GPU Jobs.

Commands:
    python3 hc.py init
    python3 hc.py stage <label> <seed_base>
    python3 hc.py reset
    python3 hc.py job-manifest <label> <job_name> <image>
    python3 hc.py eval <label>
    python3 hc.py keep <label>
    python3 hc.py mark <label> <event>
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import time

SCOPE_PATHS = ("src", "tests", "hs_connectors")
STATE_DIR = pathlib.Path(".hc")
STATE_FILE = STATE_DIR / "state.json"
CAND_DIR = pathlib.Path("cand")
EVIDENCE_DIR = pathlib.Path("evidence")
PREFIX = "online-bench-result "
ATOL, RTOL = 1e-4, 1e-2
K_DRIFT = 3.0
MIN_REL_GAIN = 0.01


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        capture_output=True, text=True, check=check,
    )


def read_baseline() -> dict:
    for path in (pathlib.Path("inputs/baseline/BASELINE.json"), pathlib.Path("BASELINE.json")):
        if path.exists():
            return json.loads(path.read_text()).get("detail") or {}
    sys.exit("inputs/baseline/BASELINE.json not found")


def load_state() -> dict:
    if not STATE_FILE.exists():
        sys.exit("run `python3 hc.py init` first")
    return json.loads(STATE_FILE.read_text())


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2) + "\n")


def mark(label: str, event: str) -> None:
    with open("timeline.jsonl", "a") as f:
        f.write(json.dumps({"label": label, "event": event, "t": round(time.time(), 1)}) + "\n")


def worst_scaled_diff(a: list[float], b: list[float]) -> float:
    worst = 0.0
    for x, y in zip(a, b):
        scale = ATOL + RTOL * max(abs(x), abs(y))
        worst = max(worst, abs(x - y) / scale)
    return worst


def restore_scope(target_sha: str) -> None:
    for d in SCOPE_PATHS:
        git("rm", "-rf", "--ignore-unmatch", "--", d, check=False)
        p = pathlib.Path(d)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink(missing_ok=True)
        if git("cat-file", "-e", f"{target_sha}:{d}", check=False).returncode == 0:
            git("checkout", target_sha, "--", d)
    git("reset", "-q", "HEAD", "--", *SCOPE_PATHS, check=False)


def cmd_init() -> None:
    anchor = read_baseline()
    workload = anchor.get("workload") or {}
    base_sha = str(workload.get("base_sha") or anchor.get("pinned") or "")
    if not base_sha:
        sys.exit("BASELINE.json carries no base_sha")
    series = anchor.get("loss_series") or []
    drift = 0.0
    if len(series) >= 2:
        drift = max(
            worst_scaled_diff(series[i], series[j])
            for i in range(len(series))
            for j in range(i + 1, len(series))
        )
    state = {
        "base_sha": base_sha,
        "best_sha": base_sha,
        "best_label": "baseline",
        "baseline_step_ms": float(anchor["step_ms_median"]),
        "best_step_ms": float(anchor["step_ms_median"]),
        "baseline_noise_floor": float(anchor.get("noise_floor") or 0.0),
        "baseline_peak_mb": anchor.get("peak_mem_mb"),
        "baseline_drift": drift,
        "baseline_band": max(1.0, K_DRIFT * drift),
        "baseline_loss_0": series[0] if series else [],
        "workload": workload,
    }
    save_state(state)
    CAND_DIR.mkdir(exist_ok=True)
    EVIDENCE_DIR.mkdir(exist_ok=True)
    for name in ("timeline.jsonl", "results.jsonl", "best.patch"):
        pathlib.Path(name).touch()
    print(json.dumps({
        "ok": True,
        "base_sha": base_sha[:12],
        "baseline_step_ms": state["baseline_step_ms"],
        "baseline_noise_floor": state["baseline_noise_floor"],
        "min_gain_ms": round(max(state["baseline_noise_floor"], MIN_REL_GAIN * state["best_step_ms"]), 3),
        "workload": workload,
    }))


def cmd_stage(label: str, seed_base: str) -> None:
    if not label or not label.replace("-", "").isalnum() or label != label.lower():
        sys.exit("label must be lowercase letters, digits, and '-'")
    state = load_state()
    base_sha = state["base_sha"]

    # Stage only scoped paths temporarily to compute exact cumulative diff vs seed.
    git("add", "-A", "--", *SCOPE_PATHS)
    rows = git("diff", "--cached", "--name-status", "--no-renames", base_sha, "--", *SCOPE_PATHS).stdout.splitlines()
    files = []
    for row in rows:
        if not row.strip():
            continue
        parts = row.split("\t", 1)
        if len(parts) == 2:
            files.append((parts[0], parts[1]))
    if not files:
        git("reset", "-q", "HEAD", "--", *SCOPE_PATHS, check=False)
        sys.exit("no edits under src/, tests/, or hs_connectors/ compared to baseline")
    deleted = [path for status, path in files if status.startswith("D")]
    if deleted:
        git("reset", "-q", "HEAD", "--", *SCOPE_PATHS, check=False)
        sys.exit(f"layer overlays cannot delete files from seed: {deleted}")

    patch_text = git("diff", "--cached", "--binary", base_sha, "--", *SCOPE_PATHS).stdout
    git("reset", "-q", "HEAD", "--", *SCOPE_PATHS, check=False)

    CAND_DIR.mkdir(exist_ok=True)
    (CAND_DIR / f"{label}.patch").write_text(patch_text)
    root = CAND_DIR / label
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    for _, rel in files:
        src_p = pathlib.Path(rel)
        dst_p = root / rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        mode = dst_p.stat().st_mode
        dst_p.chmod(mode | stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

    test_files = [
        rel for _, rel in files
        if rel.startswith("tests/")
        and rel.endswith(".py")
        and (os.path.basename(rel).startswith("test_") or rel.endswith("_test.py"))
    ]
    meta = {
        "label": label,
        "files": [rel for _, rel in files],
        "test_files": test_files,
        "patch": str(CAND_DIR / f"{label}.patch"),
    }
    (STATE_DIR / f"cand-{label}.json").write_text(json.dumps(meta, indent=2) + "\n")
    mark(label, "staged")
    print(json.dumps({
        "label": label,
        "recipe": "layer",
        "files": meta["files"],
        "test_files": test_files,
        "build": {
            "context": str(root),
            "base": seed_base,
            "script": "true",
            "path": "/work",
        },
    }))


def cmd_reset() -> None:
    state = load_state()
    restore_scope(state["best_sha"])
    print(json.dumps({"ok": True, "restored_to": state["best_label"], "sha": state["best_sha"][:12]}))


def cmd_job_manifest(label: str, job_name: str, image: str) -> None:
    state = load_state()
    w = state["workload"]
    meta_path = STATE_DIR / f"cand-{label}.json"
    test_files = json.loads(meta_path.read_text()).get("test_files", []) if meta_path.exists() else []
    pod_mem = str(w.get("pod_memory") or "64Gi")
    shm_size = str(w.get("shm_size") or "16Gi")
    deadline_s = max(1800, int(w.get("health_timeout_s") or 700) + int(w.get("train_timeout_s") or 600) * 2 + 300)
    manifest = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": job_name},
        "spec": {
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 7200,
            "activeDeadlineSeconds": deadline_s,
            "template": {
                "spec": {
                    "restartPolicy": "Never",
                    "nodeSelector": {"nvidia.com/gpu.product": str(w.get("gpu_product") or "NVIDIA-H100-80GB-HBM3")},
                    "volumes": [
                        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": shm_size}},
                        {"name": "tmp", "emptyDir": {}},
                    ],
                    "containers": [{
                        "name": "bench",
                        "image": image,
                        "command": ["/opt/vllm/bin/python", "/bench/bench_runner.py"],
                        "env": [
                            {"name": "BENCH_LABEL", "value": label},
                            {"name": "SPECULATOR_TYPE", "value": str(w.get("speculator") or "dflash2")},
                            {"name": "MODEL", "value": str(w["model"])},
                            {"name": "TARGET_LAYERS", "value": str(w["target_layers"])},
                            {"name": "DATASET", "value": str(w.get("dataset") or "hf:inference-optimization/speculators-ci-datasets:smoke_regen")},
                            {"name": "SAMPLE_SEQ_LEN", "value": str(w.get("sample_seq_len") or w["total_seq_len"])},
                            {"name": "TOTAL_SEQ_LEN", "value": str(w["total_seq_len"])},
                            {"name": "MAX_SAMPLES", "value": str(w.get("max_samples") or 50)},
                            {"name": "EPOCHS", "value": str(w.get("epochs") or 1)},
                            {"name": "MAX_STEPS", "value": "" if w.get("max_steps") is None else str(w["max_steps"])},
                            {"name": "GRADIENT_CHECKPOINTING", "value": "true" if w.get("gradient_checkpointing") else "false"},
                            {"name": "GPU_MEM_UTIL", "value": str(w["gpu_memory_utilization"])},
                            {"name": "NUM_WORKERS", "value": str(w["num_workers"])},
                            {"name": "PREFETCH_FACTOR", "value": str(w.get("prefetch_factor") or 4)},
                            {"name": "HEALTH_TIMEOUT_S", "value": str(w.get("health_timeout_s") or 700)},
                            {"name": "TRAIN_TIMEOUT_S", "value": str(w.get("train_timeout_s") or 600)},
                            {"name": "N_RUNS", "value": "1"},
                            {"name": "TEST_FILES", "value": ",".join(test_files)},
                            {"name": "HOME", "value": "/tmp"},
                            {"name": "HF_HOME", "value": "/tmp/hf"},
                        ],
                        "volumeMounts": [
                            {"name": "shm", "mountPath": "/dev/shm"},
                            {"name": "tmp", "mountPath": "/tmp"},
                        ],
                        "resources": {
                            "requests": {"cpu": "16", "memory": pod_mem, "nvidia.com/gpu": "2"},
                            "limits": {"cpu": "16", "memory": pod_mem, "nvidia.com/gpu": "2"},
                        },
                    }],
                }
            },
        },
    }
    print(json.dumps(manifest))


def cmd_eval(label: str) -> None:
    state = load_state()
    log_path = EVIDENCE_DIR / f"{label}.log"
    if not log_path.is_file():
        sys.exit(f"write the Job's `{PREFIX}...` line to {log_path} first")
    raw = log_path.read_text()
    parsed = None
    for line in raw.splitlines():
        idx = line.find(PREFIX)
        if idx >= 0:
            parsed = json.loads(line[idx + len(PREFIX):])
            break
    with open("results.jsonl", "a") as f:
        f.write(json.dumps({"label": label, "log": raw}) + "\n")
    mark(label, "measured")

    if not parsed or not parsed.get("ok"):
        err = (parsed or {}).get("error") or "missing online-bench-result line"
        print(json.dumps({"label": label, "eligible": False, "beats_threshold": False, "reason": err, "detail": parsed}))
        return

    cand_ms = float(parsed["step_ms_median"])
    base_loss = state.get("baseline_loss_0") or []
    cand_loss = parsed.get("loss_series") or []
    band = float(state.get("baseline_band") or 1.0)
    if len(cand_loss) < 30 or not base_loss:
        print(json.dumps({"label": label, "eligible": False, "beats_threshold": False, "reason": "insufficient loss values"}))
        return
    cand_diff = worst_scaled_diff(cand_loss, base_loss)
    equiv = {"pass": cand_diff <= band, "candidate_diff": round(cand_diff, 3), "band": round(band, 3)}
    if not equiv["pass"]:
        print(json.dumps({"label": label, "eligible": False, "beats_threshold": False, "reason": f"loss drift {cand_diff:.3f} > band {band:.3f}", "equivalence": equiv}))
        return

    base_peak = state.get("baseline_peak_mb")
    peak_mb = parsed.get("peak_mem_mb")
    if base_peak is not None and peak_mb is not None and peak_mb > base_peak * 1.10:
        print(json.dumps({"label": label, "eligible": False, "beats_threshold": False, "reason": f"peak_mem_mb {peak_mb:.1f} > +10% over {base_peak:.1f}"}))
        return

    best_ms = float(state["best_step_ms"])
    base_ms = float(state["baseline_step_ms"])
    min_gain = max(float(state["baseline_noise_floor"]), MIN_REL_GAIN * best_ms)
    delta_best = round(best_ms - cand_ms, 3)
    delta_base = round(base_ms - cand_ms, 3)
    beats = delta_best >= min_gain

    meta_path = STATE_DIR / f"cand-{label}.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"label": label}
    meta.update({
        "step_ms_median": cand_ms,
        "eligible": True,
        "beats_threshold": beats,
        "peak_mem_mb": peak_mb,
        "stage_ms_median": parsed.get("stage_ms_median"),
        "equivalence": equiv,
    })
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(json.dumps({
        "label": label,
        "eligible": True,
        "beats_threshold": beats,
        "step_ms_median": cand_ms,
        "delta_vs_best_ms": delta_best,
        "delta_vs_baseline_ms": delta_base,
        "min_gain_ms": round(min_gain, 3),
        "peak_mem_mb": peak_mb,
        "equivalence": equiv,
        "stage_ms_median": parsed.get("stage_ms_median"),
        "reason": "ok" if beats else f"saving {delta_best:.3f} ms below threshold {min_gain:.3f} ms",
    }))


def cmd_keep(label: str) -> None:
    state = load_state()
    patch = (CAND_DIR / f"{label}.patch").resolve()
    if not patch.is_file():
        sys.exit(f"missing patch {patch}")
    restore_scope(state["base_sha"])
    if patch.stat().st_size:
        ap = git("apply", "--binary", str(patch), check=False)
        if ap.returncode != 0:
            sys.exit(f"git apply {patch} failed: {ap.stderr}")
    git("add", "-A", "--", *SCOPE_PATHS)
    git(
        "-c", "user.name=crucible",
        "-c", "user.email=crucible@local",
        "-c", "commit.gpgsign=false",
        "commit", "-q", "--allow-empty", "-m", f"Keep candidate {label}",
    )
    new_sha = git("rev-parse", "HEAD").stdout.strip()
    shutil.copyfile(patch, "best.patch")
    state["best_sha"] = new_sha
    state["best_label"] = label
    meta_path = STATE_DIR / f"cand-{label}.json"
    if meta_path.exists():
        ms = json.loads(meta_path.read_text()).get("step_ms_median")
        if isinstance(ms, (int, float)) and ms > 0:
            state["best_step_ms"] = float(ms)
    save_state(state)
    mark(label, "kept")
    print(json.dumps({
        "ok": True,
        "best_label": label,
        "best_sha": new_sha[:12],
        "best_step_ms": state["best_step_ms"],
    }))


def main(argv: list[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    cmd = argv[0]
    if cmd == "init" and len(argv) == 1:
        cmd_init()
    elif cmd == "stage" and len(argv) == 3:
        cmd_stage(argv[1], argv[2])
    elif cmd == "reset" and len(argv) == 1:
        cmd_reset()
    elif cmd == "job-manifest" and len(argv) == 4:
        cmd_job_manifest(argv[1], argv[2], argv[3])
    elif cmd == "eval" and len(argv) == 2:
        cmd_eval(argv[1])
    elif cmd == "keep" and len(argv) == 2:
        cmd_keep(argv[1])
    elif cmd == "mark" and len(argv) == 3:
        mark(argv[1], argv[2])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
