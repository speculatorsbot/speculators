#!/usr/bin/env python3
"""Frozen online benchmark runner baked into /bench/bench_runner.py of the seed image.

Runs inside a 2x H100 Kueue Job (as an arbitrary non-root OpenShift UID).
Writes exclusively to /tmp, runs import smoke + touched pytest before booting vLLM,
executes N_RUNS cold online cycles against frozen /bench/launch_vllm.py, and prints
one structured `online-bench-result {...}` line on stdout.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

PREFIX = "online-bench-result "
SMOKE_DATASET = "hf:inference-optimization/speculators-ci-datasets:smoke_regen"
DEFAULT_SPECULATOR = "dflash2"
MAX_SAMPLES = 50
EPOCHS = 1
LR = "3e-4"
NUM_LAYERS = "3"
BLOCK_SIZE = "8"
MAX_ANCHORS = "3072"
MARKOV_RANK = "256"
MARKOV_HEAD_TYPE = "vanilla"
LOSS_FN = '{"ce": 0.1, "tv": 0.9}'
DRAFT_VOCAB = "8192"
HIDDEN_STATES_BACKEND = "file"
PORT = 8321
WARMUP_STEPS = 10
MIN_STEPS = 30
MAX_HANG_RETRIES = 1
PYTEST_TIMEOUT_S = 180
PYTHON = "/opt/vllm/bin/python"


def build_train_cmd(cfg: dict) -> list[str]:
    spec = cfg["speculator"]
    workers = cfg["num_workers"]
    target_layers = cfg["target_layers"].split()
    cmd = [
        PYTHON, "-m", "speculators", "train",
        "--verifier-name-or-path", cfg["model"],
        "--data-path", "/tmp/data",
        "--vllm-endpoint", f"http://127.0.0.1:{PORT}/v1",
        "--save-path", "/tmp/ckpt",
        "--epochs", str(cfg["epochs"]),
        "--total-seq-len", str(cfg["total_seq_len"]),
        "--speculator-type", spec,
        "--log-freq", "1",
        "--num-workers", str(workers),
        "--hidden-states-backend", HIDDEN_STATES_BACKEND,
        "--on-missing", "generate",
        "--on-generate", "delete",
        "--target-layer-ids", *target_layers,
        "--loss-fn", LOSS_FN,
    ]
    if workers > 0:
        cmd += ["--prefetch-factor", str(cfg["prefetch_factor"])]
    if cfg.get("max_steps"):
        cmd += ["--max-steps", str(cfg["max_steps"])]
    if cfg.get("gradient_checkpointing"):
        cmd.append("--gradient-checkpointing")

    if spec == "dflash2":
        cmd += [
            "--num-layers", "5",
            "--block-size", "16",
            "--max-anchors", "768",
            "--no-sample-from-anchor",
            "--lr", "6e-4",
            "--per-position-loss-weight", "fixed-exp-decay",
            "--dflash-decay-gamma", "4",
            "--selector-loss-alpha", "0.1",
            "--optimizer", "muon",
            "--muon-lr", "7.5e-4",
            "--muon-momentum", "0.95",
            "--muon-weight-decay", "0.1",
            "--muon-ns-steps", "5",
            "--muon-adjust-lr-fn", "match_rms_adamw",
        ]
    elif spec == "dflash":
        cmd += [
            "--num-layers", "5",
            "--block-size", "16",
            "--max-anchors", "768",
            "--no-sample-from-anchor",
            "--lr", "6e-4",
            "--per-position-loss-weight", "dpace",
            "--dflash-decay-gamma", "4",
            "--optimizer", "muon",
            "--muon-lr", "7.5e-4",
            "--muon-momentum", "0.95",
            "--muon-weight-decay", "0.1",
            "--muon-ns-steps", "5",
            "--muon-adjust-lr-fn", "match_rms_adamw",
        ]
    else:
        cmd += [
            "--draft-vocab-size", DRAFT_VOCAB,
            "--lr", LR,
            "--num-layers", NUM_LAYERS,
            "--block-size", BLOCK_SIZE,
            "--max-anchors", MAX_ANCHORS,
            "--markov-rank", MARKOV_RANK,
            "--markov-head-type", MARKOV_HEAD_TYPE,
            "--enable-confidence-head",
            "--confidence-head-with-markov",
            "--confidence-head-alpha", "1.0",
        ]
    return cmd


class BenchError(Exception):
    def __init__(self, error: str, **extra: object) -> None:
        super().__init__(error)
        self.error = error
        self.extra = extra


class TrainHangError(BenchError):
    pass


def emit(payload: dict) -> None:
    print(PREFIX + json.dumps(payload), flush=True)


def base_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = "/work/src:/work/hs_connectors/src"
    env.setdefault("HOME", "/tmp")
    env.setdefault("HF_HOME", "/tmp/hf")
    env.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/inductor")
    env.setdefault("TRITON_CACHE_DIR", "/tmp/triton")
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    return env


def kill_server(pid: int | None) -> None:
    if pid is None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        except OSError:
            pass
        if sig == signal.SIGTERM:
            for _ in range(15):
                try:
                    os.killpg(pid, 0)
                except ProcessLookupError:
                    return
                time.sleep(1)


def parse_train_log(text: str) -> list[dict]:
    steps: list[dict] = []
    blocks = re.split(r"global_step=\d+", text)[1:]
    num = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
    for block in blocks:
        pairs = dict(re.findall(rf"([A-Za-z_][\w/]*)={num}", block))
        if "profile/step_ms" not in pairs:
            continue
        mem_vals = [
            float(v) for k, v in pairs.items() if k.startswith("profile/memory_mb/")
        ]
        stage_ms = {
            k.removeprefix("profile/"): float(v)
            for k, v in pairs.items()
            if k.startswith("profile/") and k.endswith("_ms")
        }
        steps.append({
            "step_ms": float(pairs["profile/step_ms"]),
            "fetch_ms": float(pairs["profile/fetch_ms"]) if "profile/fetch_ms" in pairs else None,
            "stage_ms": stage_ms,
            "loss": float(pairs["train/loss"]) if "train/loss" in pairs else None,
            "peak_mem_mb": max(mem_vals) if mem_vals else None,
        })
    return steps


def run_tests(env: dict[str, str], test_files: list[str]) -> dict:
    smoke = subprocess.run(
        [PYTHON, "-c", "import speculators; import hs_connectors"],
        cwd="/work", env=env, capture_output=True, text=True, timeout=60,
    )
    if smoke.returncode != 0:
        raise BenchError(
            "import smoke check failed",
            stderr=(smoke.stdout + smoke.stderr)[-1500:],
        )
    if not test_files:
        return {"ran": 0, "files": [], "passed": True}
    test_env = dict(env, CUDA_VISIBLE_DEVICES="1")
    try:
        res = subprocess.run(
            [PYTHON, "-m", "pytest", "-q", *test_files],
            cwd="/work", env=test_env, capture_output=True, text=True, timeout=PYTEST_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        raise BenchError(f"pytest exceeded {PYTEST_TIMEOUT_S}s", test_files=test_files)
    if res.returncode != 0:
        raise BenchError(
            "touched unit tests failed",
            test_files=test_files,
            pytest_output=(res.stdout + res.stderr)[-2000:],
        )
    return {"ran": len(test_files), "files": test_files, "passed": True}


def run_one_cycle(cfg: dict, env: dict[str, str], run_idx: int) -> dict:
    for p in ("/tmp/hs", "/tmp/data", "/tmp/ckpt", "/tmp/train.log", "/tmp/server.log", "/tmp/prep.log"):
        path = pathlib.Path(p)
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink(missing_ok=True)

    target_layers = cfg["target_layers"].split()
    server_env = dict(env, CUDA_VISIBLE_DEVICES="0")
    server_cmd = [
        PYTHON, "/bench/scripts/launch_vllm.py",
        cfg["model"],
        "--target-layer-ids", *target_layers,
        "--hidden-states-path", "/tmp/hs",
        "--hidden-states-backend", HIDDEN_STATES_BACKEND,
        "--",
        "--port", str(PORT),
        "--enforce-eager",
        "--max-model-len", str(cfg["sample_seq_len"] + 1),
        "--gpu-memory-utilization", str(cfg["gpu_mem_util"]),
        "--disable-uvicorn-access-log",
    ]
    t_boot = time.monotonic()
    server_log_file = open("/tmp/server.log", "wb")
    server_proc = subprocess.Popen(
        server_cmd,
        cwd="/work",
        env=server_env,
        stdout=server_log_file,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + cfg["health_timeout_s"]
        healthy = False
        while time.monotonic() < deadline:
            if server_proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        healthy = True
                        break
            except Exception:
                pass
            time.sleep(3)
        vllm_boot_s = round(time.monotonic() - t_boot, 1)
        if not healthy:
            server_log_file.flush()
            tail = pathlib.Path("/tmp/server.log").read_text(errors="replace")[-1500:]
            raise BenchError(f"run {run_idx}: vLLM server not healthy", server_log=tail)

        t_prep = time.monotonic()
        prep_cmd = [
            PYTHON, "-m", "speculators", "prepare-data",
            "--model", cfg["model"],
            "--data", cfg["dataset"],
            "--output", "/tmp/data",
            "--max-samples", str(cfg["max_samples"]),
            "--seq-length", str(cfg["sample_seq_len"]),
        ]
        if cfg["speculator"] == "dspark":
            prep_cmd.append("--no-skip-token-freq")
        if cfg["dataset"] == SMOKE_DATASET:
            prep_cmd += ["--render-endpoint", f"http://127.0.0.1:{PORT}"]
        with open("/tmp/prep.log", "wb") as pf:
            prep = subprocess.run(
                prep_cmd, cwd="/work", env=env, stdout=pf, stderr=subprocess.STDOUT, timeout=600,
            )
        prep_s = round(time.monotonic() - t_prep, 1)
        if prep.returncode != 0:
            tail = pathlib.Path("/tmp/prep.log").read_text(errors="replace")[-1500:]
            raise BenchError(f"run {run_idx}: prepare-data failed", log=tail)

        train_env = dict(env, CUDA_VISIBLE_DEVICES="1")
        train_cmd = build_train_cmd(cfg)
        t_train = time.monotonic()
        with open("/tmp/train.log", "wb") as tf:
            train_proc = subprocess.Popen(
                train_cmd,
                cwd="/work",
                env=train_env,
                stdout=tf,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                rc = train_proc.wait(timeout=cfg["train_timeout_s"])
            except subprocess.TimeoutExpired:
                kill_server(train_proc.pid)
                train_tail = pathlib.Path("/tmp/train.log").read_text(errors="replace")[-1500:]
                server_tail = pathlib.Path("/tmp/server.log").read_text(errors="replace")[-1200:]
                raise TrainHangError(
                    f"run {run_idx}: training exceeded {cfg['train_timeout_s']}s",
                    train_log_tail=train_tail,
                    server_log_tail=server_tail,
                )
        train_s = round(time.monotonic() - t_train, 1)
        if rc != 0:
            tail = pathlib.Path("/tmp/train.log").read_text(errors="replace")[-2000:]
            raise BenchError(f"run {run_idx}: training exited nonzero ({rc})", stderr=tail)

        log_text = pathlib.Path("/tmp/train.log").read_text(errors="replace")
        steps = parse_train_log(log_text)
        if len(steps) < MIN_STEPS:
            raise BenchError(
                f"run {run_idx}: only {len(steps)} logged steps (minimum {MIN_STEPS})",
                train_log_tail=log_text[-1500:],
            )
        steady = steps[WARMUP_STEPS:]
        step_median = statistics.median(s["step_ms"] for s in steady)
        sum_step_s = sum(s["step_ms"] for s in steps) / 1000.0
        if step_median <= 0 or sum_step_s > train_s * 1.5 + 30.0:
            raise BenchError(
                f"run {run_idx}: step timing inconsistent with wall clock",
                step_ms_median=step_median,
                sum_step_s=round(sum_step_s, 1),
                wall_s=train_s,
            )
        fetch_vals = [s["fetch_ms"] for s in steady if s.get("fetch_ms") is not None]
        fetch_median = statistics.median(fetch_vals) if fetch_vals else None
        stage_keys = sorted({k for s in steady for k in (s.get("stage_ms") or {})})
        stage_ms = {
            k: round(statistics.median(s["stage_ms"][k] for s in steady if k in (s.get("stage_ms") or {})), 3)
            for k in stage_keys
        }
        peak_mb = max((s["peak_mem_mb"] for s in steps if s.get("peak_mem_mb") is not None), default=None)
        loss_series = [s["loss"] for s in steps if s.get("loss") is not None]
        return {
            "step_ms_median": round(step_median, 3),
            "fetch_frac": round(fetch_median / step_median, 4) if fetch_median is not None and step_median else None,
            "stage_ms_median": stage_ms,
            "peak_mem_mb": peak_mb,
            "loss_series": loss_series[:60],
            "logged_steps": len(steps),
            "vllm_boot_s": vllm_boot_s,
            "prep_s": prep_s,
            "wall_s": train_s,
            "sum_step_s": round(sum_step_s, 1),
        }
    finally:
        kill_server(server_proc.pid)
        server_log_file.close()


def main() -> None:
    label = os.environ.get("BENCH_LABEL", "cand")
    raw_max_steps = os.environ.get("MAX_STEPS", "").strip()
    total_seq_len = int(os.environ.get("TOTAL_SEQ_LEN", "65536"))
    sample_seq_len = min(int(os.environ.get("SAMPLE_SEQ_LEN", str(total_seq_len))), total_seq_len)
    cfg = {
        "speculator": os.environ.get("SPECULATOR_TYPE", DEFAULT_SPECULATOR),
        "model": os.environ["MODEL"],
        "target_layers": os.environ["TARGET_LAYERS"],
        "dataset": os.environ.get("DATASET", SMOKE_DATASET),
        "sample_seq_len": sample_seq_len,
        "total_seq_len": total_seq_len,
        "max_samples": int(os.environ.get("MAX_SAMPLES", str(MAX_SAMPLES))),
        "epochs": int(os.environ.get("EPOCHS", str(EPOCHS))),
        "max_steps": int(raw_max_steps) if raw_max_steps and raw_max_steps != "None" else None,
        "gradient_checkpointing": os.environ.get("GRADIENT_CHECKPOINTING", "false").lower() in ("true", "1", "on", "yes"),
        "gpu_mem_util": float(os.environ.get("GPU_MEM_UTIL", "0.5")),
        "num_workers": int(os.environ.get("NUM_WORKERS", "16")),
        "prefetch_factor": int(os.environ.get("PREFETCH_FACTOR", "4")),
        "health_timeout_s": int(os.environ.get("HEALTH_TIMEOUT_S", "700")),
        "train_timeout_s": int(os.environ.get("TRAIN_TIMEOUT_S", "600")),
        "n_runs": int(os.environ.get("N_RUNS", "1")),
    }
    raw_tests = os.environ.get("TEST_FILES", "").strip()
    test_files = [t for t in raw_tests.split(",") if t] if raw_tests else []
    env = base_env()

    gpu_proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    gpu_name = (gpu_proc.stdout.strip().splitlines() or ["unknown"])[0]

    try:
        tests_info = run_tests(env, test_files)
        cycles = []
        hang_retries = []
        for idx in range(cfg["n_runs"]):
            retries = 0
            while True:
                try:
                    cycles.append(run_one_cycle(cfg, env, idx))
                    hang_retries.append(retries)
                    break
                except TrainHangError:
                    if retries >= MAX_HANG_RETRIES:
                        raise
                    retries += 1
        medians = [c["step_ms_median"] for c in cycles]
        stage_keys = sorted({k for c in cycles for k in (c.get("stage_ms_median") or {})})
        stage_ms = {
            k: round(statistics.median(c["stage_ms_median"][k] for c in cycles if k in (c.get("stage_ms_median") or {})), 3)
            for k in stage_keys
        }
        emit({
            "ok": True,
            "label": label,
            "gpu": gpu_name,
            "step_ms_median": round(statistics.median(medians), 3),
            "run_medians": medians,
            "noise_floor": round(max(medians) - min(medians), 3) if len(medians) > 1 else 0.0,
            "peak_mem_mb": max((c["peak_mem_mb"] for c in cycles if c.get("peak_mem_mb") is not None), default=None),
            "fetch_frac": cycles[0]["fetch_frac"],
            "stage_ms_median": stage_ms,
            "loss_series": cycles[0]["loss_series"],
            "logged_steps": cycles[0]["logged_steps"],
            "vllm_boot_s": [c["vllm_boot_s"] for c in cycles],
            "prep_s": [c["prep_s"] for c in cycles],
            "wall_s": [c["wall_s"] for c in cycles],
            "hang_retries": hang_retries,
            "tests": tests_info,
        })
    except BenchError as exc:
        emit({"ok": False, "label": label, "gpu": gpu_name, "error": exc.error, **exc.extra})
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001
        emit({"ok": False, "label": label, "gpu": gpu_name, "error": f"{type(exc).__name__}: {exc}"})
        sys.exit(0)


if __name__ == "__main__":
    main()
