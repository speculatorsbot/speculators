#!/usr/bin/env python3
"""Crucible gate for online training-step ms/step optimization.

Runs on the run pod (no GPU). Archives committed HEAD, restores the pinned
server launcher over any candidate edits to it, provisions a 2x H100 pod
(vLLM server on GPU 0, trainer on GPU 1), and executes the frozen online
workload.

Modes:
- --baseline: N_RUNS=3 cold cycles on base_sha, writes BASELINE.json, exits 1
  on failure so optimize never runs against a broken anchor.
- --bench: 1 cold cycle + touched pytest on optimize's candidate, updates
  bench-state/state.json and writes BENCH.json for the next revise round.
- --select-best: restores src/, tests/, hs_connectors/ to bench's best_sha
  after the revise loop settles so bank, measure, and publish always see the
  fastest verified tree.
- --restore-best: workspace helper for optimize to revert a rejected round.
- default (measure): N_RUNS=3 cold cycles on HEAD, checks equivalence, peak
  memory (+10%), and combined noise floor; writes MEASURE.json and DIFF.patch.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time
import uuid

SPECULATORS = ("dflash2", "dflash", "dspark")
DEFAULT_SPECULATOR = "dflash2"
# Per-model target layers (3-layer default for dspark; 5-layer evenly spaced for
# dflash/dflash2 so 5 target + last layer = 6 tensors), vLLM GPU memory fraction
# (32B is ~65.5 GB bf16 on an 80 GB H100), host RAM, and cold-boot health timeout.
MODEL_PROFILES: dict[str, dict] = {
    "Qwen/Qwen3-0.6B": {"target_layers": "2 14 25", "target_layers_5": "1 7 13 19 25", "gpu_mem_util": 0.50, "pod_memory": "64Gi", "health_timeout_s": 700, "train_timeout_s": 360},
    "Qwen/Qwen3-1.7B": {"target_layers": "2 14 25", "target_layers_5": "1 7 13 19 25", "gpu_mem_util": 0.50, "pod_memory": "64Gi", "health_timeout_s": 700, "train_timeout_s": 420},
    "Qwen/Qwen3-4B":   {"target_layers": "2 18 33", "target_layers_5": "1 9 17 25 33", "gpu_mem_util": 0.50, "pod_memory": "64Gi", "health_timeout_s": 700, "train_timeout_s": 480},
    "Qwen/Qwen3-8B":   {"target_layers": "2 18 33", "target_layers_5": "1 9 17 25 33", "gpu_mem_util": 0.50, "pod_memory": "64Gi", "health_timeout_s": 800, "train_timeout_s": 600},
    "Qwen/Qwen3-14B":  {"target_layers": "2 20 37", "target_layers_5": "1 10 19 28 37", "gpu_mem_util": 0.65, "pod_memory": "64Gi", "health_timeout_s": 900, "train_timeout_s": 750},
    "Qwen/Qwen3-32B":  {"target_layers": "2 32 61", "target_layers_5": "1 16 31 46 61", "gpu_mem_util": 0.90, "pod_memory": "96Gi", "health_timeout_s": 1200, "train_timeout_s": 1000},
}
DEFAULT_MODEL = "Qwen/Qwen3-8B"
SMOKE_DATASET = "hf:inference-optimization/speculators-ci-datasets:smoke_regen"
TUTORIAL_DATASET = "hf:inference-optimization/speculators-ci-datasets:tutorial_regen"
SEQ_LENS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
DEFAULT_SEQ_LEN = 65536
SAMPLE_SEQ_LENS = (512, 1024, 2048, 4096, 8192)
DEFAULT_SAMPLE_SEQ_LEN = 4096
MAX_SAMPLES = 50
EPOCHS = 1
LARGE_EPOCHS = 4
LARGE_MAX_STEPS = 45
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

WORKERS = (0, 1, 2, 4, 8, 12, 16, 32)
DEFAULT_WORKERS = 8
PREFETCH_FACTORS = (1, 2, 4, 8)
DEFAULT_PREFETCH = 2
SCOPE_PATHS = ("src", "tests", "hs_connectors")

N_RUNS = 3
WARMUP_STEPS = 10
MIN_STEPS = 30

GPU_PRODUCT = "NVIDIA-H100-80GB-HBM3"
GPU_NAME_SUBSTR = "H100"

READY_TIMEOUT_S = 1200
CYCLE_TIMEOUT_S = 1800
MAX_HANG_RETRIES = 1
POD_DEADLINE_S = 3900
BENCH_POD_DEADLINE_S = 2700
POLL_INTERVAL_S = 15
PYTEST_TIMEOUT_S = 180

ATOL, RTOL = 1e-4, 1e-2
K_DRIFT = 3.0

BASELINE_PATHS = (
    pathlib.Path("inputs/baseline/BASELINE.json"),
    pathlib.Path("BASELINE.json"),
)
BENCH_PATHS = (
    pathlib.Path("inputs/bench/BENCH.json"),
    pathlib.Path("BENCH.json"),
)
BENCH_STATE_PATH = pathlib.Path("bench-state/state.json")

KUBECONFIG = os.environ.get("KUBECONFIG") or (
    "/etc/kube/kubeconfig" if os.path.exists("/etc/kube/kubeconfig") else None
)

DEFAULT_IMAGE = "quay.io/crucible-ai/sandbox-vllm-latest-nm-opencode:latest"


class GateTerminated(BaseException):
    """Raised on SIGTERM/SIGINT so the finally block deletes the 2-GPU pod."""


class GateFailure(Exception):
    """Structured failure caught by the active gate mode's emitter."""

    def __init__(self, detail: dict) -> None:
        super().__init__(str(detail.get("error", "gate failure")))
        self.detail = detail


class TrainHangError(GateFailure):
    """Raised when a training epoch exceeds train_timeout_s (eligible for 1 clean retry)."""


def _handle_signal(signum: int, _frame: object) -> None:
    raise GateTerminated(f"received signal {signum}")


def load_inputs() -> dict:
    path = os.environ.get("CRUCIBLE_INPUTS_FILE")
    raw = os.environ.get("CRUCIBLE_INPUTS")
    try:
        if path and os.path.exists(path):
            data = json.load(open(path))
            return data if isinstance(data, dict) else {}
        if raw:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        pass
    return {}


def load_params() -> dict:
    params = load_inputs().get("params")
    return params if isinstance(params, dict) else {}


def load_optimize_output() -> dict:
    opt = load_inputs().get("optimize")
    return opt if isinstance(opt, dict) else {}


def _read_first_json(paths: tuple[pathlib.Path, ...]) -> dict:
    for path in paths:
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                continue
    return {}


def read_baseline() -> dict:
    return _read_first_json(BASELINE_PATHS)


def read_bench_artifact() -> dict:
    return _read_first_json(BENCH_PATHS)


def write_json_atomic(path: pathlib.Path, payload: dict) -> str:
    rendered = json.dumps(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(rendered + "\n")
    tmp_path.replace(path)
    return rendered


def write_diff(base_sha: str | None) -> None:
    if not base_sha:
        pathlib.Path("DIFF.patch").write_bytes(b"")
        return
    diff = subprocess.run(
        ["git", "diff", f"{base_sha}..HEAD", "--", *SCOPE_PATHS],
        capture_output=True,
    )
    pathlib.Path("DIFF.patch").write_bytes(
        diff.stdout if diff.returncode == 0 else b""
    )


def emit_result(
    payload: dict,
    *,
    baseline_mode: bool,
    base_sha: str | None = None,
    exit_code: int = 0,
) -> None:
    out_path = pathlib.Path("BASELINE.json" if baseline_mode else "MEASURE.json")
    rendered = write_json_atomic(out_path, payload)
    if not baseline_mode:
        write_diff(base_sha)
    print(rendered, flush=True)
    sys.exit(exit_code)


def fail(
    detail: dict,
    *,
    baseline_mode: bool,
    base_sha: str | None = None,
) -> None:
    print(f"gate: failed: {detail.get('error', 'unknown')}", file=sys.stderr)
    emit_result(
        {"valid": False, "score": 0.0, "detail": detail},
        baseline_mode=baseline_mode,
        base_sha=base_sha,
        exit_code=1 if baseline_mode else 0,
    )


def git_rev_parse(ref: str = "HEAD") -> str:
    out = subprocess.run(
        ["git", "rev-parse", ref], capture_output=True, text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def is_valid_commit_from_base(sha: str, base_sha: str) -> bool:
    if not sha:
        return False
    exists = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        capture_output=True,
    ).returncode == 0
    if not exists:
        return False
    if not base_sha or sha == base_sha:
        return True
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", base_sha, sha],
        capture_output=True,
    ).returncode == 0


def scope_tree_fingerprint(ref: str) -> str:
    """Deterministic fingerprint of src/, tests/, and hs_connectors/ at ref."""
    out = subprocess.run(
        ["git", "ls-tree", ref, "--", *SCOPE_PATHS],
        capture_output=True, text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def restore_scope_paths(target_sha: str, *, commit: bool) -> bool:
    """Restore src/, tests/, and hs_connectors/ to exact tree state at target_sha."""
    if not target_sha:
        return False
    if scope_tree_fingerprint("HEAD") == scope_tree_fingerprint(target_sha):
        return False

    for path_name in SCOPE_PATHS:
        subprocess.run(
            ["git", "rm", "-rf", "--ignore-unmatch", "--", path_name],
            capture_output=True, check=False,
        )
        p = pathlib.Path(path_name)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink(missing_ok=True)
        has_path = subprocess.run(
            ["git", "cat-file", "-e", f"{target_sha}:{path_name}"],
            capture_output=True,
        ).returncode == 0
        if has_path:
            co = subprocess.run(
                ["git", "checkout", target_sha, "--", path_name],
                capture_output=True, text=True,
            )
            if co.returncode != 0:
                raise GateFailure({
                    "error": f"git checkout {target_sha[:12]} -- {path_name} failed",
                    "stderr": co.stderr[-500:],
                })

    if commit:
        diff_cached = subprocess.run(
            ["git", "diff", "--cached", "--quiet"], capture_output=True,
        )
        if diff_cached.returncode != 0:
            res = subprocess.run(
                [
                    "git",
                    "-c", "user.name=crucible",
                    "-c", "user.email=crucible@local",
                    "-c", "commit.gpgsign=false",
                    "commit", "-q", "-m",
                    f"Restore best verified candidate ({target_sha[:12]})",
                ],
                capture_output=True, text=True,
            )
            if res.returncode != 0:
                raise GateFailure({
                    "error": f"committing restored tree {target_sha[:12]} failed",
                    "stderr": res.stderr[-500:],
                })
    return True


def detect_branch() -> str:
    out = subprocess.run(
        ["git", "symbolic-ref", "--short", "-q", "HEAD"],
        capture_output=True, text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def ensure_base_branch(requested: str, *, baseline_mode: bool) -> None:
    current = detect_branch()
    origin_ref = f"refs/remotes/origin/{requested}"
    has_origin = subprocess.run(
        ["git", "rev-parse", "--verify", "-q", origin_ref],
        capture_output=True,
    ).returncode == 0

    if requested != current or not has_origin:
        fetch = subprocess.run(
            ["git", "fetch", "origin", f"refs/heads/{requested}:{origin_ref}"],
            capture_output=True, text=True,
        )
        if fetch.returncode != 0:
            fail(
                {
                    "error": f"git fetch origin {requested!r} failed",
                    "stderr": fetch.stderr[-500:],
                },
                baseline_mode=baseline_mode,
            )

    if requested != current:
        checkout = subprocess.run(
            ["git", "checkout", "-B", requested, f"origin/{requested}"],
            capture_output=True, text=True,
        )
        if checkout.returncode != 0:
            fail(
                {
                    "error": f"git checkout {requested!r} failed",
                    "stderr": checkout.stderr[-500:],
                },
                baseline_mode=baseline_mode,
            )


def resolve_base(baseline_mode: bool, params: dict) -> str:
    if baseline_mode:
        requested = str(params.get("base_branch") or "").strip()
        if requested:
            ensure_base_branch(requested, baseline_mode=True)
        head = git_rev_parse("HEAD")
        if not head:
            fail(
                {"error": "cannot resolve HEAD as the base commit"},
                baseline_mode=True,
            )
        return head

    detail = read_baseline().get("detail", {})
    base = (detail.get("workload") or {}).get("base_sha") or detail.get("pinned")
    if not base:
        raise GateFailure({
            "error": "BASELINE.json carries no base_sha; the baseline task "
                     "must run first and record the commit it measured"
        })
    return str(base)


def _mem_gi(spec: str) -> int:
    return int(str(spec).rstrip("Gi"))


def build_train_cmd_args(workload: dict, *, data_path: str, endpoint: str) -> list[str]:
    spec = str(workload.get("speculator") or DEFAULT_SPECULATOR)
    workers = int(workload["num_workers"])
    prefetch = int(workload.get("prefetch_factor", DEFAULT_PREFETCH))
    args = [
        "--verifier-name-or-path", str(workload["model"]),
        "--data-path", data_path,
        "--vllm-endpoint", endpoint,
        "--save-path", "/tmp/ckpt",
        "--epochs", str(workload.get("epochs", EPOCHS)),
        "--total-seq-len", str(workload["total_seq_len"]),
        "--speculator-type", spec,
        "--log-freq", "1",
        "--num-workers", str(workers),
        "--hidden-states-backend", HIDDEN_STATES_BACKEND,
        "--on-missing", "generate",
        "--on-generate", "delete",
        "--target-layer-ids", *str(workload["target_layers"]).split(),
        "--loss-fn", LOSS_FN,
    ]
    if workers > 0:
        args += ["--prefetch-factor", str(prefetch)]
    max_steps = workload.get("max_steps")
    if max_steps:
        args += ["--max-steps", str(int(max_steps))]
    if workload.get("gradient_checkpointing"):
        args.append("--gradient-checkpointing")

    if spec == "dflash2":
        args += [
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
        args += [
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
        args += [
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
    return args


def resolve_workload(
    base_sha: str, params: dict, *, baseline_mode: bool
) -> dict:
    anchor_detail = read_baseline().get("detail", {}) if not baseline_mode else {}
    anchor_w = anchor_detail.get("workload") or {}

    speculator = str(params.get("speculator") or anchor_w.get("speculator") or DEFAULT_SPECULATOR)
    if speculator not in SPECULATORS:
        raise GateFailure({
            "error": f"speculator {speculator!r} is not one this gate measures",
            "accepted": list(SPECULATORS),
        })

    model = str(params.get("model") or anchor_w.get("model") or DEFAULT_MODEL)
    if model not in MODEL_PROFILES:
        raise GateFailure({
            "error": f"model {model!r} is not one this gate measures",
            "accepted": list(MODEL_PROFILES),
        })
    profile = MODEL_PROFILES[model]

    raw_seq = params.get("total_seq_len")
    if raw_seq is None:
        raw_seq = anchor_w.get("total_seq_len")
    try:
        seq_len = int(raw_seq) if raw_seq is not None else DEFAULT_SEQ_LEN
    except (TypeError, ValueError):
        raise GateFailure({"error": f"total_seq_len {raw_seq!r} is not an integer"})
    if seq_len not in SEQ_LENS:
        raise GateFailure({
            "error": f"total_seq_len {seq_len} is not one this gate measures",
            "accepted": list(SEQ_LENS),
        })

    raw_sample_seq = params.get("sample_seq_len")
    if raw_sample_seq is None:
        raw_sample_seq = anchor_w.get("sample_seq_len")
    try:
        sample_seq_len = int(raw_sample_seq) if raw_sample_seq is not None else DEFAULT_SAMPLE_SEQ_LEN
    except (TypeError, ValueError):
        raise GateFailure({"error": f"sample_seq_len {raw_sample_seq!r} is not an integer"})
    if sample_seq_len not in SAMPLE_SEQ_LENS:
        raise GateFailure({
            "error": f"sample_seq_len {sample_seq_len} is not one this gate measures",
            "accepted": list(SAMPLE_SEQ_LENS),
        })
    sample_seq_len = min(sample_seq_len, seq_len)

    raw_workers = params.get("num_workers")
    if raw_workers is None:
        raw_workers = anchor_w.get("num_workers", anchor_detail.get("num_workers"))
    if raw_workers is None:
        workers = DEFAULT_WORKERS
    else:
        try:
            workers = int(raw_workers)
        except (TypeError, ValueError):
            raise GateFailure({"error": f"num_workers {raw_workers!r} is not an integer"})
    if workers not in WORKERS:
        raise GateFailure({
            "error": f"num_workers {workers} is not one this gate measures",
            "accepted": list(WORKERS),
        })

    raw_prefetch = params.get("prefetch_factor")
    if raw_prefetch is None:
        raw_prefetch = anchor_w.get("prefetch_factor")
    try:
        prefetch = int(raw_prefetch) if raw_prefetch is not None else DEFAULT_PREFETCH
    except (TypeError, ValueError):
        raise GateFailure({"error": f"prefetch_factor {raw_prefetch!r} is not an integer"})
    if prefetch not in PREFETCH_FACTORS:
        raise GateFailure({
            "error": f"prefetch_factor {prefetch} is not one this gate measures",
            "accepted": list(PREFETCH_FACTORS),
        })

    raw_gc = params.get("gradient_checkpointing")
    if raw_gc is None:
        grad_ckpt = bool(anchor_w.get("gradient_checkpointing", False))
    else:
        grad_ckpt = str(raw_gc).strip().lower() in ("on", "true", "1", "yes")

    use_tutorial = seq_len >= 4096 or speculator in ("dflash", "dflash2")
    if use_tutorial:
        dataset = TUTORIAL_DATASET
        avg_tokens = max(sample_seq_len // 2, 512)
        max_samples = min(5000, max(200, (seq_len * 60) // avg_tokens))
        epochs = LARGE_EPOCHS
        max_steps: int | None = LARGE_MAX_STEPS
    else:
        dataset = SMOKE_DATASET
        max_samples = MAX_SAMPLES
        epochs = EPOCHS
        max_steps = None

    target_layers = (
        profile["target_layers_5"]
        if speculator in ("dflash", "dflash2")
        else profile["target_layers"]
    )
    if seq_len >= 32768:
        shm_size = "96Gi"
        min_mem_gi = 256
        train_timeout_s = max(int(profile["train_timeout_s"]), 1200)
    elif seq_len >= 16384:
        shm_size = "32Gi"
        min_mem_gi = 128
        train_timeout_s = max(int(profile["train_timeout_s"]), 900)
    else:
        shm_size = "16Gi"
        min_mem_gi = 64
        train_timeout_s = int(profile["train_timeout_s"])
    pod_memory = f"{max(_mem_gi(profile['pod_memory']), min_mem_gi)}Gi"

    base_branch = (
        params.get("base_branch")
        or anchor_w.get("base_branch")
        or detect_branch()
        or "main"
    )
    return {
        "base_sha": base_sha,
        "base_branch": str(base_branch),
        "speculator": speculator,
        "model": model,
        "target_layers": target_layers,
        "gpu_memory_utilization": profile["gpu_mem_util"],
        "pod_memory": pod_memory,
        "shm_size": shm_size,
        "health_timeout_s": profile["health_timeout_s"],
        "train_timeout_s": train_timeout_s,
        "dataset": dataset,
        "sample_seq_len": sample_seq_len,
        "total_seq_len": seq_len,
        "max_samples": max_samples,
        "epochs": epochs,
        "max_steps": max_steps,
        "num_workers": workers,
        "prefetch_factor": prefetch,
        "gradient_checkpointing": grad_ckpt,
        "n_runs": N_RUNS,
        "gpu_product": GPU_PRODUCT,
        "source": "params" if params else ("anchor" if anchor_w else "defaults"),
    }


def workload_id(w: dict) -> str:
    return "|".join(
        str(w.get(k))
        for k in (
            "base_sha",
            "speculator",
            "model",
            "sample_seq_len",
            "total_seq_len",
            "num_workers",
            "prefetch_factor",
            "gradient_checkpointing",
            "n_runs",
            "gpu_product",
        )
    )


def kubectl(
    args: list[str],
    *,
    stdin: bytes | None = None,
    timeout: int | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if KUBECONFIG:
        env["KUBECONFIG"] = KUBECONFIG
    return subprocess.run(
        ["kubectl", *args],
        input=stdin,
        capture_output=True,
        text=False,
        timeout=timeout,
        check=check,
        env=env,
    )


def namespace() -> str:
    try:
        with open("/var/run/secrets/kubernetes.io/serviceaccount/namespace") as f:
            return f.read().strip()
    except OSError:
        return "crucible-work"


def pod_manifest(
    name: str,
    ns: str,
    image: str,
    pull_secret: str | None,
    pod_memory: str = "64Gi",
    shm_size: str = "16Gi",
    deadline_s: int = POD_DEADLINE_S,
) -> dict:
    # activeDeadlineSeconds guarantees the 2-GPU pod cannot leak even on SIGKILL.
    spec: dict = {
        "restartPolicy": "Never",
        "activeDeadlineSeconds": deadline_s,
        "serviceAccountName": "crucible-turn",
        "nodeSelector": {"nvidia.com/gpu.product": GPU_PRODUCT},
        "containers": [{
            "name": "bench",
            "image": image,
            "command": ["sleep", "infinity"],
            "securityContext": {"runAsUser": 0},
            "resources": {
                "limits": {
                    "nvidia.com/gpu": "2",
                    "cpu": "16",
                    "memory": pod_memory,
                }
            },
            "env": [{"name": "HF_HOME", "value": "/tmp/hf"}],
            "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}],
        }],
        # Default 64Mi /dev/shm wedges PyTorch DataLoader workers + large hidden-state batches.
        "volumes": [{
            "name": "dshm",
            "emptyDir": {"medium": "Memory", "sizeLimit": shm_size},
        }],
    }
    if pull_secret:
        spec["imagePullSecrets"] = [{"name": pull_secret}]
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": name,
            "namespace": ns,
            "labels": {"app": "speculators-online-bench"},
        },
        "spec": spec,
    }


def wait_ready(name: str, ns: str) -> str:
    deadline = time.monotonic() + READY_TIMEOUT_S
    last_summary = ""
    last_status: dict = {}
    while time.monotonic() < deadline:
        out = kubectl(["get", "pod", name, "-n", ns, "-o", "json"])
        status = json.loads(out.stdout).get("status") or {}
        last_status = status
        phase = status.get("phase") or "Unknown"
        if phase == "Failed":
            raise GateFailure({
                "error": f"measure pod {name} reached Failed phase",
                "reason": status.get("reason", ""),
                "message": status.get("message", ""),
            })
        waiting_reasons = []
        for cst in status.get("containerStatuses", []):
            waiting = cst.get("state", {}).get("waiting", {})
            reason = waiting.get("reason", "")
            if reason in ("ImagePullBackOff", "ErrImagePull", "CrashLoopBackOff"):
                raise GateFailure({
                    "error": f"measure pod {name}: {reason}",
                    "message": waiting.get("message", ""),
                })
            if reason:
                waiting_reasons.append(f"{reason}: {waiting.get('message', '')}".strip(": "))
        cond_summary = []
        for cond in status.get("conditions", []):
            if cond.get("type") == "Ready" and cond.get("status") == "True":
                return "ready"
            if cond.get("status") != "True" and (cond.get("reason") or cond.get("message")):
                cond_summary.append(f"{cond.get('type')}={cond.get('reason', '')} ({cond.get('message', '')})")
        summary = f"phase={phase}"
        if waiting_reasons:
            summary += " waiting=" + "; ".join(waiting_reasons)
        elif cond_summary:
            summary += " " + "; ".join(cond_summary)
        if summary != last_summary:
            print(f"gate: pod {name} {summary[:240]}", file=sys.stderr)
            last_summary = summary
        time.sleep(POLL_INTERVAL_S)

    events_proc = kubectl(
        [
            "get", "events", "-n", ns,
            "--field-selector", f"involvedObject.name={name}",
            "--sort-by=.lastTimestamp",
        ],
        timeout=30,
        check=False,
    )
    raise GateFailure({
        "error": f"measure pod {name} not Ready within {READY_TIMEOUT_S}s",
        "phase": last_status.get("phase"),
        "conditions": [
            {k: c.get(k) for k in ("type", "status", "reason", "message") if c.get(k)}
            for c in (last_status.get("conditions") or [])
        ],
        "container_statuses": [
            {"name": c.get("name"), "ready": c.get("ready"), "state": c.get("state")}
            for c in (last_status.get("containerStatuses") or [])
        ],
        "events": events_proc.stdout.decode(errors="replace")[-1500:],
    })


def parse_train_log(text: str) -> dict:
    """Parse global_step=N metric blocks into per-step timing and loss records."""
    steps: list[dict] = []
    blocks = re.split(r"global_step=\d+", text)[1:]
    num = r"([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)"
    for block in blocks:
        pairs = dict(re.findall(rf"([A-Za-z_][\w/]*)={num}", block))
        if "profile/step_ms" not in pairs:
            continue
        mem_vals = [
            float(v)
            for k, v in pairs.items()
            if k.startswith("profile/memory_mb/")
        ]
        stage_ms = {
            k.removeprefix("profile/"): float(v)
            for k, v in pairs.items()
            if k.startswith("profile/") and k.endswith("_ms")
        }
        steps.append({
            "step_ms": float(pairs["profile/step_ms"]),
            "fetch_ms": (
                float(pairs["profile/fetch_ms"])
                if "profile/fetch_ms" in pairs
                else None
            ),
            "stage_ms": stage_ms,
            "loss": (
                float(pairs["train/loss"])
                if "train/loss" in pairs
                else None
            ),
            "peak_mem_mb": max(mem_vals) if mem_vals else None,
        })
    return {"steps": steps}


def aggregate_stage_medians(cycles: list[dict]) -> dict[str, float]:
    keys: set[str] = set()
    for cycle in cycles:
        keys.update((cycle.get("stage_ms_median") or {}).keys())
    out: dict[str, float] = {}
    for key in sorted(keys):
        vals = [
            cycle["stage_ms_median"][key]
            for cycle in cycles
            if key in (cycle.get("stage_ms_median") or {})
        ]
        if vals:
            out[key] = round(statistics.median(vals), 3)
    return out


def worst_scaled_diff(a: list[float], b: list[float]) -> float:
    worst = 0.0
    for x, y in zip(a, b):
        scale = ATOL + RTOL * max(abs(x), abs(y))
        worst = max(worst, abs(x - y) / scale)
    return worst


def prepare_bench_pod(
    name: str,
    ns: str,
    image: str,
    pull_secret: str | None,
    base_sha: str,
    workload: dict,
    *,
    deadline_s: int,
) -> str:
    """Create a 2-GPU pod, unpack committed HEAD with pinned launcher, return GPU name."""
    archive = subprocess.run(
        ["git", "archive", "--format=tar", "HEAD"],
        capture_output=True, check=False,
    )
    if archive.returncode != 0:
        raise GateFailure({
            "error": "git archive HEAD failed (the gate measures committed state)",
            "stderr": archive.stderr.decode(errors="replace")[:500],
        })
    harness = subprocess.run(
        ["git", "show", f"{base_sha}:scripts/launch_vllm.py"],
        capture_output=True, check=False,
    )
    if harness.returncode != 0:
        raise GateFailure({
            "error": f"restoring pinned launcher from {base_sha[:12]} failed",
            "stderr": harness.stderr.decode(errors="replace")[:500],
        })

    kubectl(
        ["apply", "-f", "-"],
        stdin=json.dumps(
            pod_manifest(
                name,
                ns,
                image,
                pull_secret,
                workload["pod_memory"],
                shm_size=str(workload.get("shm_size") or "16Gi"),
                deadline_s=deadline_s,
            )
        ).encode(),
    )
    wait_ready(name, ns)
    kubectl(["exec", "-n", ns, name, "--", "mkdir", "-p", "/work"])
    kubectl(
        ["exec", "-i", "-n", ns, name, "--", "tar", "-x", "-C", "/work"],
        stdin=archive.stdout,
    )
    kubectl(
        [
            "exec", "-i", "-n", ns, name, "--", "sh", "-c",
            "cat > /work/scripts/launch_vllm.py",
        ],
        stdin=harness.stdout,
    )
    for install_args in (
        ["uv", "pip", "install", "--python", "/opt/vllm/bin/python", "-q", "scipy"],
        ["uv", "pip", "install", "--python", "/opt/vllm/bin/python", "-q", "/work"],
        ["uv", "pip", "install", "--python", "/opt/vllm/bin/python", "-q", "-e", "/work/hs_connectors"],
    ):
        res = kubectl(["exec", "-n", ns, name, "--", *install_args], check=False)
        if res.returncode != 0:
            raise GateFailure({
                "error": f"bench pod install failed: {' '.join(install_args[-2:])}",
                "stderr": res.stderr.decode(errors="replace")[-1200:],
            })

    gpu = kubectl([
        "exec", "-n", ns, name, "--", "sh", "-c",
        "nvidia-smi --query-gpu=name --format=csv,noheader | head -1",
    ])
    gpu_name = gpu.stdout.decode(errors="replace").strip()
    if GPU_NAME_SUBSTR not in gpu_name:
        raise GateFailure({
            "error": f"measure pod GPU is not {GPU_NAME_SUBSTR}",
            "gpu": gpu_name,
        })
    return gpu_name


def run_touched_tests(ns: str, pod: str, base_sha: str) -> dict:
    """Fail fast on import errors or touched pytest failures before booting vLLM."""
    smoke = kubectl(
        [
            "exec", "-n", ns, pod, "--", "sh", "-c",
            "cd /work && PYTHONPATH=/work/src:/work/hs_connectors/src "
            "/opt/vllm/bin/python -c 'import speculators; import hs_connectors'",
        ],
        timeout=60,
        check=False,
    )
    if smoke.returncode != 0:
        raise GateFailure({
            "error": "import smoke check failed before vLLM boot",
            "stderr": (smoke.stdout + smoke.stderr).decode(errors="replace")[-1500:],
        })

    diff = subprocess.run(
        ["git", "diff", "--name-only", "--diff-filter=AM", f"{base_sha}..HEAD", "--", "tests"],
        capture_output=True, text=True, check=False,
    )
    test_files = [
        line.strip()
        for line in diff.stdout.splitlines()
        if line.strip().endswith(".py")
        and (
            os.path.basename(line.strip()).startswith("test_")
            or line.strip().endswith("_test.py")
        )
    ]
    if not test_files:
        return {"ran": 0, "files": [], "passed": True}

    inst = kubectl(
        [
            "exec", "-n", ns, pod, "--", "uv", "pip", "install",
            "--python", "/opt/vllm/bin/python", "-q", "pytest",
        ],
        timeout=120,
        check=False,
    )
    if inst.returncode != 0:
        raise GateFailure({
            "error": "failed to install pytest on bench pod",
            "stderr": inst.stderr.decode(errors="replace")[-800:],
        })

    quoted = " ".join(shlex.quote(f) for f in test_files)
    try:
        res = kubectl(
            [
                "exec", "-n", ns, pod, "--", "sh", "-c",
                "cd /work && PYTHONPATH=/work/src:/work/hs_connectors/src "
                f"CUDA_VISIBLE_DEVICES=1 /opt/vllm/bin/python -m pytest -q {quoted}",
            ],
            timeout=PYTEST_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise GateFailure({
            "error": f"touched unit tests exceeded {PYTEST_TIMEOUT_S}s",
            "test_files": test_files,
        })
    if res.returncode != 0:
        raise GateFailure({
            "error": "touched unit tests failed",
            "test_files": test_files,
            "pytest_output": (res.stdout + res.stderr).decode(errors="replace")[-2000:],
        })
    return {"ran": len(test_files), "files": test_files, "passed": True}


def run_cycle(ns: str, pod: str, run_idx: int, workload: dict) -> dict:
    """One full cold cycle: fresh server, fresh data dir, one benchmark training pass."""
    speculator = str(workload.get("speculator") or DEFAULT_SPECULATOR)
    model = workload["model"]
    target_layers = workload["target_layers"]
    sample_seq_len = int(workload.get("sample_seq_len") or workload["total_seq_len"])
    dataset = str(workload.get("dataset") or SMOKE_DATASET)
    max_samples = int(workload.get("max_samples") or MAX_SAMPLES)
    gpu_mem_util = workload["gpu_memory_utilization"]
    health_timeout_s = workload["health_timeout_s"]
    train_timeout_s = int(workload.get("train_timeout_s") or CYCLE_TIMEOUT_S)
    health_polls = max(120, health_timeout_s // 5)

    def sh(cmd: str, timeout: int | None = CYCLE_TIMEOUT_S):
        return kubectl(
            ["exec", "-n", ns, pod, "--", "sh", "-c", cmd],
            timeout=timeout,
            check=False,
        )

    # Bracket pattern prevents pkill -f from matching its own sh -c argv.
    cold = sh(
        "pkill -9 -f '[s]peculators train' >/dev/null 2>&1 || true; "
        "[ -f /tmp/server.pid ] && kill -TERM -$(cat /tmp/server.pid) >/dev/null 2>&1; "
        f"for i in $(seq 1 20); do curl -sf -m 2 http://localhost:{PORT}/health "
        ">/dev/null 2>&1 || break; sleep 3; done; "
        "[ -f /tmp/server.pid ] && kill -KILL -$(cat /tmp/server.pid) >/dev/null 2>&1; "
        f"curl -sf -m 2 http://localhost:{PORT}/health >/dev/null 2>&1 && echo PORT-STILL-BOUND; "
        "rm -rf /tmp/hs /work/data /tmp/ckpt /tmp/train.log /tmp/server.log; "
        "[ ! -e /tmp/ckpt ] || echo COLD-STATE-FAILED; true",
        timeout=180,
    )
    if cold.returncode != 0 or b"COLD-STATE-FAILED" in cold.stdout or b"PORT-STILL-BOUND" in cold.stdout:
        diag = sh(
            "cat /tmp/server.pid 2>/dev/null; echo ---; "
            "ps -ef | grep -v grep | grep -E 'launch_vllm|vllm|EngineCore' | head -6; echo ---; "
            "ls /tmp/ckpt 2>/dev/null | head -3; echo ---; "
            f"curl -sf -m 2 http://localhost:{PORT}/health >/dev/null 2>&1 && echo port-answers || echo port-free",
            timeout=60,
        )
        raise GateFailure({
            "error": f"run {run_idx}: could not clear previous cycle's state",
            "signal": cold.stdout.decode(errors="replace")[-200:],
            "diag": diag.stdout.decode(errors="replace")[-800:],
        })

    server = (
        "cd /work && PYTHONPATH=/work/src:/work/hs_connectors/src CUDA_VISIBLE_DEVICES=0 "
        "VLLM_USE_FLASHINFER_SAMPLER=0 "
        "setsid sh -c 'echo $$ > /tmp/server.pid; exec /opt/vllm/bin/python "
        "scripts/launch_vllm.py "
        f"{model} --target-layer-ids {target_layers} "
        "--hidden-states-path /tmp/hs --hidden-states-backend file -- "
        f"--port {PORT} --enforce-eager --max-model-len {sample_seq_len + 1} "
        f"--gpu-memory-utilization {gpu_mem_util} --disable-uvicorn-access-log' "
        "> /tmp/server.log 2>&1 < /dev/null & echo started"
    )
    try:
        sh(server, timeout=60)
    except subprocess.TimeoutExpired:
        pass
    health = sh(
        f"for i in $(seq 1 {health_polls}); do curl -sf http://localhost:{PORT}/health >/dev/null 2>&1 "
        "&& { echo HEALTHY; exit 0; }; sleep 5; done; "
        "echo UNHEALTHY; tail -40 /tmp/server.log; exit 1",
        timeout=health_timeout_s + 120,
    )
    if health.returncode != 0 or b"HEALTHY" not in health.stdout:
        raise GateFailure({
            "error": f"run {run_idx}: vLLM server did not become healthy",
            "server_log": health.stdout.decode(errors="replace")[-1500:],
            "stderr": health.stderr.decode(errors="replace")[-1000:],
        })

    # No "| tail" pipe: preserve prepare-data's real exit status under sh -c.
    prep_extra = ""
    if speculator == "dspark":
        prep_extra += " --no-skip-token-freq"
    if dataset == SMOKE_DATASET:
        prep_extra += f" --render-endpoint http://localhost:{PORT}"
    prep = (
        "cd /work && PYTHONPATH=/work/src:/work/hs_connectors/src "
        "/opt/vllm/bin/python -m speculators prepare-data "
        f"--model {shlex.quote(model)} --data {shlex.quote(dataset)} --output /work/data "
        f"--max-samples {max_samples} --seq-length {sample_seq_len}{prep_extra} > /tmp/prep.log 2>&1"
    )
    prep_run = sh(prep)
    if prep_run.returncode != 0:
        prep_log = sh("tail -30 /tmp/prep.log", timeout=60)
        raise GateFailure({
            "error": f"run {run_idx}: prepare-data exited nonzero",
            "log": prep_log.stdout.decode(errors="replace")[-1500:],
        })
    data_count_proc = sh("find /work/data -type f 2>/dev/null | wc -l", timeout=60)
    try:
        file_count = int(data_count_proc.stdout.decode(errors="replace").strip().splitlines()[-1])
    except (IndexError, ValueError):
        file_count = 0
    if data_count_proc.returncode != 0 or file_count == 0:
        prep_log = sh("tail -20 /tmp/prep.log", timeout=60)
        raise GateFailure({
            "error": f"run {run_idx}: prepare-data produced no dataset files",
            "file_count": file_count,
            "prep_tail": prep_log.stdout.decode(errors="replace")[-1000:],
        })

    train_args = " ".join(
        shlex.quote(a)
        for a in build_train_cmd_args(
            workload, data_path="/work/data", endpoint=f"http://localhost:{PORT}/v1"
        )
    )
    train = (
        "cd /work && PYTHONPATH=/work/src:/work/hs_connectors/src CUDA_VISIBLE_DEVICES=1 "
        f"/opt/vllm/bin/python -m speculators train {train_args} > /tmp/train.log 2>&1"
    )
    t0 = time.monotonic()
    try:
        train_run = sh(train, timeout=train_timeout_s)
    except subprocess.TimeoutExpired:
        train_tail = sh("tail -25 /tmp/train.log 2>/dev/null", timeout=30).stdout.decode(errors="replace")[-1500:]
        server_tail = sh("tail -20 /tmp/server.log 2>/dev/null", timeout=30).stdout.decode(errors="replace")[-1200:]
        procs = sh(
            "ps -eo pid,ppid,stat,etime,args | grep -v grep | grep -E 'python|launch_vllm|EngineCore|APIServer' | head -24",
            timeout=30,
        ).stdout.decode(errors="replace")[-1200:]
        shm_df = sh("df -h /dev/shm /tmp 2>/dev/null", timeout=30).stdout.decode(errors="replace")[-400:]
        gpu_apps = sh(
            "nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>/dev/null | head -6",
            timeout=30,
        ).stdout.decode(errors="replace")[-400:]
        sh(
            "pkill -9 -f '[s]peculators train' >/dev/null 2>&1 || true; "
            "[ -f /tmp/server.pid ] && kill -TERM -$(cat /tmp/server.pid) >/dev/null 2>&1; "
            "sleep 3; [ -f /tmp/server.pid ] && kill -KILL -$(cat /tmp/server.pid) >/dev/null 2>&1; true",
            timeout=60,
        )
        raise TrainHangError({
            "error": f"run {run_idx}: training exceeded {train_timeout_s}s",
            "train_log_tail": train_tail,
            "server_log_tail": server_tail,
            "procs": procs,
            "shm_df": shm_df,
            "gpu_apps": gpu_apps,
        })
    wall_s = time.monotonic() - t0
    if train_run.returncode != 0:
        log = sh("tail -40 /tmp/train.log", timeout=60)
        srv_log = sh("tail -25 /tmp/server.log", timeout=30)
        pod_diag = ""
        try:
            pinfo = json.loads(kubectl(["get", "pod", pod, "-n", ns, "-o", "json"], timeout=30).stdout)
            st = pinfo.get("status") or {}
            cs = (st.get("containerStatuses") or [{}])[0]
            term = (cs.get("state") or {}).get("terminated") or (cs.get("lastState") or {}).get("terminated") or {}
            pod_diag = (
                f"phase={st.get('phase')} reason={st.get('reason') or term.get('reason') or ''} "
                f"exit={term.get('exitCode')} msg={st.get('message') or term.get('message') or ''}"
            ).strip()
        except Exception:
            pass
        train_tail = log.stdout.decode(errors="replace")[-2000:]
        exec_err = train_run.stderr.decode(errors="replace")[-600:]
        srv_tail = srv_log.stdout.decode(errors="replace")[-800:]
        summary_hint = next(
            (ln.strip() for ln in reversed(train_tail.splitlines()) if ln.strip()),
            exec_err.strip() or pod_diag,
        )[:220]
        raise GateFailure({
            "error": f"run {run_idx}: training exited nonzero (rc={train_run.returncode}): {summary_hint}",
            "returncode": train_run.returncode,
            "pod_status": pod_diag,
            "exec_stderr": exec_err,
            "stderr": train_tail,
            "server_log_tail": srv_tail,
        })

    log_out = sh("cat /tmp/train.log", timeout=120)
    log_text = log_out.stdout.decode(errors="replace")
    parsed = parse_train_log(log_text)
    steps = parsed["steps"]
    if len(steps) < MIN_STEPS:
        tail = sh("tail -25 /tmp/train.log", timeout=60)
        raise GateFailure({
            "error": (
                f"run {run_idx}: only {len(steps)} logged steps "
                f"(minimum {MIN_STEPS}) — a shortened epoch is a different workload"
            ),
            "raw_global_step_markers": log_text.count("global_step="),
            "train_log_tail": tail.stdout.decode(errors="replace")[-1500:],
        })

    sh(
        "kill -TERM -$(cat /tmp/server.pid 2>/dev/null) >/dev/null 2>&1; "
        "sleep 5; kill -KILL -$(cat /tmp/server.pid 2>/dev/null) >/dev/null 2>&1; true",
        timeout=60,
    )

    steady = steps[WARMUP_STEPS:]
    if not steady:
        raise GateFailure({"error": f"run {run_idx}: no steady-state steps after warmup"})
    step_median = statistics.median(s["step_ms"] for s in steady)
    sum_step_s = sum(s["step_ms"] for s in steps) / 1000.0
    if step_median <= 0 or sum_step_s > wall_s * 1.5 + 30.0:
        raise GateFailure({
            "error": f"run {run_idx}: logged step timing inconsistent with wall clock",
            "step_ms_median": step_median,
            "sum_step_s": round(sum_step_s, 1),
            "wall_s": round(wall_s, 1),
        })

    fetch_samples = [s["fetch_ms"] for s in steady if s.get("fetch_ms") is not None]
    fetch_median = statistics.median(fetch_samples) if fetch_samples else None
    stage_keys: set[str] = set()
    for s in steady:
        stage_keys.update((s.get("stage_ms") or {}).keys())
    stage_ms_median = {
        k: round(statistics.median(s["stage_ms"][k] for s in steady if k in (s.get("stage_ms") or {})), 3)
        for k in sorted(stage_keys)
    }
    peak_mb = max(
        (s["peak_mem_mb"] for s in steps if s.get("peak_mem_mb") is not None),
        default=None,
    )
    loss_series = [s["loss"] for s in steps if s.get("loss") is not None]
    return {
        "step_ms_median": step_median,
        "fetch_ms_median": fetch_median,
        "fetch_frac": (
            round(fetch_median / step_median, 4)
            if fetch_median is not None and step_median
            else None
        ),
        "stage_ms_median": stage_ms_median,
        "peak_mem_mb": peak_mb,
        "loss_series": loss_series,
        "logged_steps": len(steps),
        "wall_s": round(wall_s, 1),
        "sum_step_s": round(sum_step_s, 1),
        "hang_retries": 0,
    }


def run_cycle_with_hang_retry(ns: str, pod: str, run_idx: int, workload: dict) -> dict:
    """Retry a hung training cycle once cleanly; deterministic failures never retry."""
    for attempt in range(MAX_HANG_RETRIES + 1):
        try:
            cycle = run_cycle(ns, pod, run_idx, workload)
            cycle["hang_retries"] = attempt
            return cycle
        except TrainHangError as exc:
            if attempt >= MAX_HANG_RETRIES:
                exc.detail["hang_retries"] = attempt
                raise
            print(
                f"gate: {exc.detail.get('error')}; retrying cycle {run_idx} cleanly "
                f"({attempt + 1}/{MAX_HANG_RETRIES})",
                file=sys.stderr,
            )
    raise AssertionError("unreachable")


def check_equivalence(cycles: list[dict], anchor: dict) -> dict:
    series = anchor.get("loss_series", [])
    if len(series) < 2 or not series[0] or not series[1]:
        raise GateFailure({"error": "BASELINE.json carries no drift pair for equivalence band"})
    drift = max(
        worst_scaled_diff(series[i], series[j])
        for i in range(len(series))
        for j in range(i + 1, len(series))
    )
    band = max(1.0, K_DRIFT * drift)
    cand_diffs = []
    compared_min = None
    for idx, cycle in enumerate(cycles):
        cand_series = cycle["loss_series"]
        if len(cand_series) < MIN_STEPS:
            raise GateFailure({
                "error": (
                    f"cycle {idx}: only {len(cand_series)} train/loss "
                    f"values logged (minimum {MIN_STEPS})"
                ),
                "note": "cannot verify numerical equivalence without loss logs",
            })
        compared = min(len(cand_series), len(series[0]))
        compared_min = compared if compared_min is None else min(compared_min, compared)
        cand_diffs.append(worst_scaled_diff(cand_series, series[0]))
    worst_cand_diff = max(cand_diffs)
    return {
        "pass": worst_cand_diff <= band,
        "baseline_drift": round(drift, 3),
        "candidate_diff": round(worst_cand_diff, 3),
        "cycle_diffs": [round(d, 3) for d in cand_diffs],
        "band": round(band, 3),
        "compared_values": compared_min or 0,
    }


def load_bench_state(base_sha: str, anchor: dict) -> dict:
    baseline_ms = anchor.get("step_ms_median")
    default_state = {
        "round": 0,
        "best_sha": base_sha,
        "best_step_ms": baseline_ms if isinstance(baseline_ms, (int, float)) else 0.0,
        "best_stage_ms": anchor.get("stage_ms_median") or {},
        "history": [],
    }
    if not BENCH_STATE_PATH.exists():
        return default_state
    try:
        state = json.loads(BENCH_STATE_PATH.read_text())
        if not isinstance(state, dict):
            return default_state
    except (OSError, ValueError):
        return default_state

    best_sha = str(state.get("best_sha") or "")
    if not is_valid_commit_from_base(best_sha, base_sha):
        best_sha = base_sha
        best_step_ms = default_state["best_step_ms"]
        best_stage_ms = default_state["best_stage_ms"]
    else:
        raw_best = state.get("best_step_ms")
        best_step_ms = (
            float(raw_best)
            if isinstance(raw_best, (int, float)) and raw_best > 0
            else default_state["best_step_ms"]
        )
        best_stage_ms = (
            state.get("best_stage_ms")
            if isinstance(state.get("best_stage_ms"), dict)
            else default_state["best_stage_ms"]
        )
    history = state.get("history")
    return {
        "round": int(state.get("round") or 0),
        "best_sha": best_sha,
        "best_step_ms": best_step_ms,
        "best_stage_ms": best_stage_ms,
        "history": history if isinstance(history, list) else [],
    }


def resolve_best_sha() -> tuple[str, str]:
    """Return (base_sha, best_sha) validated against git history."""
    anchor = read_baseline().get("detail") or {}
    base_sha = str((anchor.get("workload") or {}).get("base_sha") or anchor.get("pinned") or "")
    if not base_sha:
        return "", ""
    for candidate_src in (read_bench_artifact(), _read_first_json((BENCH_STATE_PATH,))):
        best_sha = str(candidate_src.get("best_sha") or "")
        if is_valid_commit_from_base(best_sha, base_sha):
            return base_sha, best_sha
    return base_sha, base_sha


def run_bench(
    image: str,
    pull_secret: str | None,
    base_sha: str,
    workload: dict,
) -> None:
    anchor = read_baseline().get("detail") or {}
    baseline_ms = anchor.get("step_ms_median")
    if baseline_ms is None:
        raise GateFailure({
            "error": "BASELINE.json is missing or carries no step_ms_median; "
                     "the baseline task must run first"
        })
    if anchor.get("workload_id") != workload_id(workload):
        raise GateFailure({
            "error": "BASELINE.json measured a different workload",
            "anchor_workload": anchor.get("workload_id"),
            "this_workload": workload_id(workload),
        })
    noise_floor = anchor.get("noise_floor")
    baseline_peak = anchor.get("peak_mem_mb")
    baseline_stage_ms = anchor.get("stage_ms_median") or {}

    opt = load_optimize_output()
    done = bool(opt.get("done"))
    summary = str(opt.get("summary") or "").strip()

    state = load_bench_state(base_sha, anchor)
    state["round"] += 1
    round_num = state["round"]
    head_sha = git_rev_parse("HEAD")
    prev_best_sha = state["best_sha"]
    prev_best_ms = float(state["best_step_ms"])

    def finish_bench(
        *,
        status: str,
        kept: bool,
        step_ms: float,
        skipped_bench: bool = False,
        cycle: dict | None = None,
        equiv: dict | None = None,
        tests_info: dict | None = None,
        error: str | None = None,
        error_detail: dict | None = None,
        gpu_name: str | None = None,
    ) -> None:
        delta_vs_best = round(prev_best_ms - step_ms, 3) if step_ms > 0 else None
        delta_vs_baseline = round(float(baseline_ms) - step_ms, 3) if step_ms > 0 else None
        entry = {
            "round": round_num,
            "sha": head_sha[:12],
            "summary": summary,
            "status": status,
            "kept": kept,
            "skipped_bench": skipped_bench,
            "step_ms_median": round(step_ms, 3) if step_ms > 0 else None,
            "delta_vs_best_ms": delta_vs_best,
            "delta_vs_baseline_ms": delta_vs_baseline,
            "peak_mem_mb": cycle.get("peak_mem_mb") if cycle else None,
            "stage_ms_median": cycle.get("stage_ms_median") if cycle else None,
            "equivalence": equiv,
            "tests": tests_info,
            "error": error,
        }
        state["history"].append(entry)
        write_json_atomic(BENCH_STATE_PATH, state)

        bench_payload = {
            "round": round_num,
            "sha": head_sha,
            "summary": summary,
            "done_requested": done,
            "status": status,
            "kept": kept,
            "skipped_bench": skipped_bench,
            "step_ms_median": round(step_ms, 3) if step_ms > 0 else 0.0,
            "delta_vs_best_ms": delta_vs_best,
            "delta_vs_baseline_ms": delta_vs_baseline,
            "best_sha": state["best_sha"],
            "best_step_ms": round(float(state["best_step_ms"]), 3),
            "best_stage_ms": state["best_stage_ms"],
            "baseline_step_ms": round(float(baseline_ms), 3),
            "baseline_noise_floor": noise_floor,
            "baseline_peak_mb": baseline_peak,
            "baseline_stage_ms": baseline_stage_ms,
            "peak_mem_mb": cycle.get("peak_mem_mb") if cycle else None,
            "fetch_frac": cycle.get("fetch_frac") if cycle else None,
            "stage_ms_median": cycle.get("stage_ms_median") if cycle else None,
            "wall_s": cycle.get("wall_s") if cycle else None,
            "logged_steps": cycle.get("logged_steps") if cycle else None,
            "equivalence": equiv,
            "tests": tests_info,
            "error": error,
            "error_detail": error_detail,
            "gpu": gpu_name,
            "next_action": (
                "run `python3 train_gate.py --restore-best` before making your next edit"
                if not kept and not skipped_bench
                else "build on current HEAD or emit done=true to proceed to 3-cycle measure"
            ),
            "history": state["history"],
        }
        write_json_atomic(pathlib.Path("BENCH.json"), bench_payload)
        emit_obj = {
            "pass": bool(done),
            "kept": bool(kept),
            "step_ms_median": round(step_ms, 3) if step_ms > 0 else 0.0,
        }
        print(json.dumps(emit_obj), flush=True)
        sys.exit(0)

    if scope_tree_fingerprint("HEAD") == scope_tree_fingerprint(prev_best_sha):
        if done:
            finish_bench(
                status="finalized",
                kept=True,
                step_ms=prev_best_ms,
                skipped_bench=True,
            )
        finish_bench(
            status="no-diff",
            kept=False,
            step_ms=prev_best_ms,
            skipped_bench=True,
            error="no changes under src/, tests/, or hs_connectors/ compared to best_sha; make an edit or set done=true",
        )

    name = f"spec-bench-{uuid.uuid4().hex[:8]}"
    ns = namespace()
    pod_created = False
    gpu_name = None
    tests_info = None
    try:
        pod_created = True
        gpu_name = prepare_bench_pod(
            name, ns, image, pull_secret, base_sha, workload,
            deadline_s=BENCH_POD_DEADLINE_S,
        )
        tests_info = run_touched_tests(ns, name, base_sha)
        cycle = run_cycle_with_hang_retry(ns, name, 0, workload)
        equiv = check_equivalence([cycle], anchor)
        if not equiv["pass"]:
            finish_bench(
                status="equivalence-fail",
                kept=False,
                step_ms=cycle["step_ms_median"],
                cycle=cycle,
                equiv=equiv,
                tests_info=tests_info,
                error="candidate is not numerically equivalent to the pinned tree",
                gpu_name=gpu_name,
            )

        peak_mb = cycle.get("peak_mem_mb")
        if (
            baseline_peak is not None
            and peak_mb is not None
            and peak_mb > baseline_peak * 1.10
        ):
            finish_bench(
                status="memory-fail",
                kept=False,
                step_ms=cycle["step_ms_median"],
                cycle=cycle,
                equiv=equiv,
                tests_info=tests_info,
                error=f"candidate peak_mem_mb {peak_mb:.1f} exceeds +10% guardrail over {baseline_peak:.1f}",
                gpu_name=gpu_name,
            )

        cand_ms = float(cycle["step_ms_median"])
        kept = cand_ms < prev_best_ms
        if kept:
            state["best_sha"] = head_sha
            state["best_step_ms"] = cand_ms
            state["best_stage_ms"] = cycle.get("stage_ms_median") or {}
        finish_bench(
            status="improved" if kept else "regressed",
            kept=kept,
            step_ms=cand_ms,
            cycle=cycle,
            equiv=equiv,
            tests_info=tests_info,
            error=(
                None
                if kept
                else f"step_ms_median {cand_ms:.3f} did not beat best {prev_best_ms:.3f}"
            ),
            gpu_name=gpu_name,
        )
    except GateFailure as exc:
        print(f"bench: candidate failed: {exc.detail.get('error')}", file=sys.stderr)
        finish_bench(
            status="error",
            kept=False,
            step_ms=0.0,
            tests_info=tests_info,
            error=str(exc.detail.get("error") or "bench failed"),
            error_detail=exc.detail,
            gpu_name=gpu_name,
        )
    except (Exception, GateTerminated) as exc:  # noqa: BLE001
        print(f"bench: unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        finish_bench(
            status="error",
            kept=False,
            step_ms=0.0,
            tests_info=tests_info,
            error=f"{type(exc).__name__}: {exc}",
            gpu_name=gpu_name,
        )
    finally:
        if pod_created:
            kubectl(
                ["delete", "pod", name, "-n", ns, "--ignore-not-found=true"],
                check=False,
                timeout=60,
            )


def run_measure_or_baseline(
    image: str,
    pull_secret: str | None,
    base_sha: str,
    baseline_mode: bool,
    workload: dict,
) -> None:
    if not baseline_mode:
        anchor = read_baseline().get("detail", {})
        baseline_ms = anchor.get("step_ms_median")
        if baseline_ms is None:
            fail(
                {
                    "error": "BASELINE.json is missing or carries no step_ms_median; "
                             "the baseline task must run first"
                },
                baseline_mode=False,
                base_sha=base_sha,
            )
        if anchor.get("workload_id") != workload_id(workload):
            fail(
                {
                    "error": "BASELINE.json measured a different workload",
                    "anchor_workload": anchor.get("workload_id"),
                    "this_workload": workload_id(workload),
                },
                baseline_mode=False,
                base_sha=base_sha,
            )
        if scope_tree_fingerprint("HEAD") == scope_tree_fingerprint(base_sha):
            emit_result(
                {
                    "valid": True,
                    "score": 0.0,
                    "detail": {
                        "step_ms_median": baseline_ms,
                        "ms_saved": 0.0,
                        "measured_saving": 0.0,
                        "floor": anchor.get("noise_floor"),
                        "candidate_spread": 0.0,
                        "noise_floor": anchor.get("noise_floor"),
                        "baseline_step_ms": baseline_ms,
                        "run_medians": anchor.get("run_medians", []),
                        "baseline_run_medians": anchor.get("run_medians", []),
                        "num_workers": workload["num_workers"],
                        "peak_mem_mb": anchor.get("peak_mem_mb"),
                        "baseline_peak_mb": anchor.get("peak_mem_mb"),
                        "peak_mb_delta": 0.0,
                        "stage_ms_median": anchor.get("stage_ms_median") or {},
                        "baseline_stage_ms": anchor.get("stage_ms_median") or {},
                        "workload": workload,
                        "git_sha": git_rev_parse("HEAD")[:12],
                        "note": "no changes under src/, tests/, or hs_connectors/ survived bench",
                    },
                },
                baseline_mode=False,
                base_sha=base_sha,
            )

    name = f"spec-online-{uuid.uuid4().hex[:8]}"
    ns = namespace()
    pod_created = False
    try:
        pod_created = True
        gpu_name = prepare_bench_pod(
            name, ns, image, pull_secret, base_sha, workload,
            deadline_s=POD_DEADLINE_S,
        )
        workers = workload["num_workers"]
        cycles = [run_cycle_with_hang_retry(ns, name, i, workload) for i in range(N_RUNS)]
        medians = [c["step_ms_median"] for c in cycles]
        tree_stat = statistics.median(medians)
        stage_ms_median = aggregate_stage_medians(cycles)
        peak_mb = max(
            (c["peak_mem_mb"] for c in cycles if c["peak_mem_mb"] is not None),
            default=None,
        )
        git_sha = git_rev_parse("HEAD")[:12]

        if baseline_mode:
            if any(len(c["loss_series"]) < MIN_STEPS for c in cycles):
                raise GateFailure({
                    "error": "baseline cycles did not produce enough train/loss values for equivalence calibration",
                    "loss_counts": [len(c["loss_series"]) for c in cycles],
                })
            emit_result(
                {
                    "valid": True,
                    "score": 0.0,
                    "detail": {
                        "step_ms_median": tree_stat,
                        "run_medians": medians,
                        "num_workers": workers,
                        "noise_floor": round(max(medians) - min(medians), 3),
                        "peak_mem_mb": peak_mb,
                        "loss_series": [c["loss_series"][:60] for c in cycles],
                        "runs": len(cycles),
                        "logged_steps": cycles[0]["logged_steps"],
                        "fetch_frac": cycles[0]["fetch_frac"],
                        "stage_ms_median": stage_ms_median,
                        "wall_s": [c["wall_s"] for c in cycles],
                        "sum_step_s": [c["sum_step_s"] for c in cycles],
                        "hang_retries": [c.get("hang_retries", 0) for c in cycles],
                        "git_sha": git_sha,
                        "pinned": base_sha,
                        "workload": workload,
                        "workload_id": workload_id(workload),
                        "gpu": gpu_name,
                        "mode": "baseline",
                    },
                },
                baseline_mode=True,
                base_sha=base_sha,
            )

        anchor = read_baseline().get("detail", {})
        baseline_ms = anchor.get("step_ms_median")
        run_medians = anchor.get("run_medians", [])
        noise_floor = anchor.get("noise_floor")
        if not run_medians or noise_floor is None:
            raise GateFailure({
                "error": "BASELINE.json carries no run medians; the online "
                         "anchor needs its sampling evidence"
            })
        baseline_peak = anchor.get("peak_mem_mb")

        equiv = check_equivalence(cycles, anchor)
        if not equiv["pass"]:
            raise GateFailure({
                "error": "candidate is not numerically equivalent to the pinned tree",
                "equivalence": equiv,
                "note": "a semantics change, not an optimization: the training "
                        "function itself moved",
            })

        if (
            baseline_peak is not None
            and peak_mb is not None
            and peak_mb > baseline_peak * 1.10
        ):
            raise GateFailure({
                "error": "candidate grows peak memory beyond the 10% guardrail",
                "baseline_peak_mb": baseline_peak,
                "candidate_peak_mb": peak_mb,
            })

        cand_spread = round(max(medians) - min(medians), 3)
        floor = round(noise_floor + cand_spread, 3)
        saving = round(baseline_ms - tree_stat, 3)
        peak_delta = (
            round(peak_mb - baseline_peak, 1)
            if peak_mb is not None and baseline_peak is not None
            else None
        )
        detail = {
            "step_ms_median": tree_stat,
            "ms_saved": saving if saving > floor else 0.0,
            "measured_saving": saving,
            "floor": floor,
            "candidate_spread": cand_spread,
            "noise_floor": noise_floor,
            "baseline_step_ms": baseline_ms,
            "run_medians": medians,
            "baseline_run_medians": run_medians,
            "num_workers": workers,
            "peak_mem_mb": peak_mb,
            "baseline_peak_mb": baseline_peak,
            "peak_mb_delta": peak_delta,
            "equivalence": equiv,
            "wall_s": [c["wall_s"] for c in cycles],
            "sum_step_s": [c["sum_step_s"] for c in cycles],
            "hang_retries": [c.get("hang_retries", 0) for c in cycles],
            "fetch_frac": cycles[0]["fetch_frac"],
            "stage_ms_median": stage_ms_median,
            "baseline_stage_ms": anchor.get("stage_ms_median") or {},
            "logged_steps": cycles[0]["logged_steps"],
            "workload": workload,
            "git_sha": git_sha,
            "gpu": gpu_name,
        }
        if saving <= 0:
            detail["note"] = "no saving over the baseline median (regression or flat)"
            emit_result(
                {"valid": True, "score": 0.0, "detail": detail},
                baseline_mode=False,
                base_sha=base_sha,
            )
        if saving <= floor:
            detail["note"] = "saving is within measurement noise; not scored"
            emit_result(
                {"valid": True, "score": 0.0, "detail": detail},
                baseline_mode=False,
                base_sha=base_sha,
            )
        emit_result(
            {"valid": True, "score": saving, "detail": detail},
            baseline_mode=False,
            base_sha=base_sha,
        )
    except GateFailure as exc:
        fail(exc.detail, baseline_mode=baseline_mode, base_sha=base_sha)
    except (Exception, GateTerminated) as exc:  # noqa: BLE001
        fail(
            {"error": f"{type(exc).__name__}: {exc}"},
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )
    finally:
        if pod_created:
            kubectl(
                ["delete", "pod", name, "-n", ns, "--ignore-not-found=true"],
                check=False,
                timeout=60,
            )


def github_api_request(
    url: str,
    token: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict]:
    """Call a GitHub API URL with the bearer token on stdin, never argv."""
    body_path: pathlib.Path | None = None
    try:
        config_lines = [
            f'url = "{url}"',
            'header = "Accept: application/vnd.github+json"',
            f'header = "Authorization: Bearer {token}"',
            "silent",
            "show-error",
            "retry = 2",
            "max-time = 20",
            'write-out = "\\n%{http_code}"',
        ]
        if method != "GET":
            config_lines.append(f'request = "{method}"')
        if payload is not None:
            body_path = pathlib.Path(f"/tmp/gh-preflight-{uuid.uuid4().hex[:8]}.json")
            body_path.write_text(json.dumps(payload))
            config_lines.append('header = "Content-Type: application/json"')
            config_lines.append(f'data = "@{body_path}"')
        proc = subprocess.run(
            ["curl", "--config", "-"],
            input="\n".join(config_lines).encode(),
            capture_output=True,
            check=False,
        )
    finally:
        if body_path is not None:
            try:
                body_path.unlink(missing_ok=True)
            except OSError:
                pass
    text = proc.stdout.decode(errors="replace")
    lines = text.splitlines()
    try:
        code = int(lines[-1]) if lines else 0
    except ValueError:
        code = 0
    body_text = "\n".join(lines[:-1]) if len(lines) > 1 else ""
    try:
        body = json.loads(body_text) if body_text else {}
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    if proc.returncode != 0 and code == 0:
        body.setdefault("message", proc.stderr.decode(errors="replace").strip())
    return code, body


def preflight_post(params: dict) -> None:
    """When post=on, verify GitHub push and PR-creation perms before GPUs."""
    if str(params.get("post", "off")) != "on":
        return
    token = os.environ.get("GITHUB_PUSH_TOKEN", "")
    if not token:
        fail(
            {"error": "post=on preflight: GITHUB_PUSH_TOKEN is unset; bind github-push secret"},
            baseline_mode=True,
        )
    fork = str(params.get("fork") or "speculatorsbot/speculators")
    upstream = str(params.get("upstream") or "vllm-project/speculators")

    user_code, user_body = github_api_request("https://api.github.com/user", token)
    actor = str(user_body.get("login") or "")
    if user_code != 200 or not actor:
        fail(
            {
                "error": f"post=on preflight: GITHUB_PUSH_TOKEN rejected by /user (HTTP {user_code})",
                "message": str(user_body.get("message") or ""),
            },
            baseline_mode=True,
        )

    fork_code, fork_body = github_api_request(f"https://api.github.com/repos/{fork}", token)
    can_push = bool((fork_body.get("permissions") or {}).get("push"))
    if fork_code != 200 or not can_push:
        fail(
            {
                "error": f"post=on preflight: actor {actor!r} lacks push access to fork {fork!r} (HTTP {fork_code})",
                "message": str(fork_body.get("message") or ""),
            },
            baseline_mode=True,
        )

    up_code, up_body = github_api_request(f"https://api.github.com/repos/{upstream}", token)
    if up_code != 200:
        fail(
            {
                "error": f"post=on preflight: upstream repo {upstream!r} not accessible (HTTP {up_code})",
                "message": str(up_body.get("message") or ""),
            },
            baseline_mode=True,
        )

    # Probe PR-create authorization without mutating GitHub: GitHub checks
    # Pull requests: Write before validating head/base, so authorized tokens
    # return 422 while fine-grained PATs missing upstream PR scope return 403.
    fork_owner = fork.split("/", 1)[0]
    pr_code, pr_body = github_api_request(
        f"https://api.github.com/repos/{upstream}/pulls",
        token,
        method="POST",
        payload={
            "title": "crucible-preflight",
            "head": f"{fork_owner}:__crucible_preflight_nonexistent__",
            "base": "__crucible_preflight_nonexistent__",
            "draft": True,
        },
    )
    if pr_code != 422:
        fail(
            {
                "error": (
                    f"post=on preflight: actor {actor!r} cannot open PRs on "
                    f"{upstream!r} (HTTP {pr_code}); grant Pull requests: "
                    f"Read & Write on {upstream} or use a classic public_repo PAT"
                ),
                "message": str(pr_body.get("message") or ""),
            },
            baseline_mode=True,
        )
    print(
        f"gate: post=on preflight ok (actor={actor}, fork={fork}, upstream={upstream})",
        file=sys.stderr,
    )


def run_select_best(*, strict: bool) -> None:
    base_sha, best_sha = resolve_best_sha()
    if not base_sha or not best_sha:
        print("gate: BASELINE.json missing base_sha; refusing select-best", file=sys.stderr)
        sys.exit(1)
    try:
        restored = restore_scope_paths(best_sha, commit=True)
    except GateFailure as exc:
        print(f"gate: restore failed: {exc.detail.get('error')}", file=sys.stderr)
        sys.exit(1)
    if strict:
        print(json.dumps({"best_sha": best_sha, "restored": restored}), flush=True)
    else:
        status = f"restored src/tests/hs_connectors to {best_sha[:12]}" if restored else f"already at best_sha {best_sha[:12]}"
        print(status, flush=True)


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--baseline",
        action="store_true",
        help="measure HEAD as the baseline anchor (N_RUNS=3, exit 1 on failure)",
    )
    mode.add_argument(
        "--bench",
        action="store_true",
        help="run 1 cold cycle + touched unit tests for the optimize revise loop",
    )
    mode.add_argument(
        "--select-best",
        action="store_true",
        help="restore src/, tests/, and hs_connectors/ to bench's best_sha",
    )
    mode.add_argument(
        "--restore-best",
        action="store_true",
        help="agent helper to revert a rejected round back to best_sha",
    )
    args = parser.parse_args()

    if args.select_best:
        run_select_best(strict=True)
        return
    if args.restore_best:
        run_select_best(strict=False)
        return

    params = load_params()
    if args.baseline:
        preflight_post(params)
    image = os.environ.get("SPEC_SANDBOX_IMAGE") or DEFAULT_IMAGE
    # crucible-pull by default: anonymous ghcr pulls fail intermittently from
    # nodes without a cached copy of the bench image.
    pull_secret = os.environ.get("SPEC_PULL_SECRET") or "crucible-pull"
    try:
        base_sha = resolve_base(args.baseline, params)
        workload = resolve_workload(base_sha, params, baseline_mode=args.baseline)
    except GateFailure as exc:
        if args.bench:
            write_json_atomic(pathlib.Path("BENCH.json"), {"error": exc.detail.get("error"), "kept": False})
            print(json.dumps({"pass": True, "kept": False, "step_ms_median": 0.0}), flush=True)
            sys.exit(0)
        fail(exc.detail, baseline_mode=args.baseline)

    print(
        f"gate: workload {workload_id(workload)} (from {workload['source']})",
        file=sys.stderr,
    )
    if args.bench:
        try:
            run_bench(image, pull_secret, base_sha, workload)
        except GateFailure as exc:
            write_json_atomic(pathlib.Path("BENCH.json"), {"error": exc.detail.get("error"), "kept": False})
            print(json.dumps({"pass": True, "kept": False, "step_ms_median": 0.0}), flush=True)
            sys.exit(0)
        return

    run_measure_or_baseline(
        image,
        pull_secret,
        base_sha,
        baseline_mode=args.baseline,
        workload=workload,
    )


if __name__ == "__main__":
    main()
