#!/usr/bin/env python3
"""crucible gate for online training-step ms/step optimization.

Runs on the run pod, which has no GPU. It archives the candidate tree (HEAD),
restores the pinned server launcher over any candidate edits to it, creates a
two-GPU pod in this namespace (vLLM server on GPU 0, trainer on GPU 1), and
runs the frozen online workload N_RUNS full cold cycles per tree.

Writes BASELINE.json (--baseline) or MEASURE.json (measure mode) and prints the
judge contract {valid, score, detail} on the last stdout line. Score is
baseline_median - candidate_median in ms/step; savings that do not exceed
baseline_noise_floor + candidate_spread score 0. Peak memory is guarded at
+10% over baseline, and loss equivalence is checked across all cycles against
K_DRIFT x baseline run-to-run drift.

In --baseline mode, any failure exits non-zero so optimize never runs against a
broken anchor. In measure mode, failures write MEASURE.json and DIFF.patch and
exit 0 with valid:false so publish still emits REPORT.md.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import signal
import statistics
import subprocess
import sys
import time
import uuid

SPECULATOR_TYPE = "dspark"
# Per-model target layers ([2, n//2, n-3] for dense Qwen3 layer counts), vLLM
# GPU memory fraction (32B is ~65.5 GB bf16 on an 80 GB H100), host RAM, and
# cold-boot health timeout (allows ~65 GB HF download for 32B).
MODEL_PROFILES: dict[str, dict] = {
    "Qwen/Qwen3-0.6B": {"target_layers": "2 14 25", "gpu_mem_util": 0.50, "pod_memory": "64Gi", "health_timeout_s": 700},
    "Qwen/Qwen3-1.7B": {"target_layers": "2 14 25", "gpu_mem_util": 0.50, "pod_memory": "64Gi", "health_timeout_s": 700},
    "Qwen/Qwen3-4B":   {"target_layers": "2 18 33", "gpu_mem_util": 0.50, "pod_memory": "64Gi", "health_timeout_s": 700},
    "Qwen/Qwen3-8B":   {"target_layers": "2 18 33", "gpu_mem_util": 0.50, "pod_memory": "64Gi", "health_timeout_s": 800},
    "Qwen/Qwen3-14B":  {"target_layers": "2 20 37", "gpu_mem_util": 0.65, "pod_memory": "64Gi", "health_timeout_s": 900},
    "Qwen/Qwen3-32B":  {"target_layers": "2 32 61", "gpu_mem_util": 0.90, "pod_memory": "96Gi", "health_timeout_s": 1200},
}
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DATASET = "hf:inference-optimization/speculators-ci-datasets:smoke_regen"
SEQ_LENS = (512, 1024, 2048, 4096)
DEFAULT_SEQ_LEN = 512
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

WORKERS = (0, 1, 2, 4, 8, 12)
DEFAULT_WORKERS = 12

# Two full cold cycles per tree so baseline + optimize + measure fit inside
# WDC's 3h launch cap. Savings must clear baseline_noise_floor + candidate_spread.
N_RUNS = 2
WARMUP_STEPS = 10
MIN_STEPS = 30

GPU_PRODUCT = "NVIDIA-H100-80GB-HBM3"
GPU_NAME_SUBSTR = "H100"

# Bounded inside the 65m task timeout so cleanup always has headroom.
READY_TIMEOUT_S = 600
CYCLE_TIMEOUT_S = 1500
POD_DEADLINE_S = 3900
POLL_INTERVAL_S = 15

ATOL, RTOL = 1e-4, 1e-2
K_DRIFT = 3.0

BASELINE_PATHS = (
    pathlib.Path("inputs/baseline/BASELINE.json"),
    pathlib.Path("BASELINE.json"),
)

KUBECONFIG = os.environ.get("KUBECONFIG") or (
    "/etc/kube/kubeconfig" if os.path.exists("/etc/kube/kubeconfig") else None
)

DEFAULT_IMAGE = (
    "ghcr.io/neuralmagic/sandbox-vllm-0.28-cc"
    "@sha256:5e8cc14184f1345ec277ab0cc5fa2eb55c4135a79f2e59e4ab01e66b985ab97f"
)


class GateTerminated(BaseException):
    """Raised on SIGTERM/SIGINT so the finally block cleans up the 2-GPU pod."""


def _handle_signal(signum: int, _frame: object) -> None:
    raise GateTerminated(f"received signal {signum}")


def load_params() -> dict:
    path = os.environ.get("CRUCIBLE_INPUTS_FILE")
    raw = os.environ.get("CRUCIBLE_INPUTS")
    try:
        if path and os.path.exists(path):
            return (json.load(open(path)) or {}).get("params") or {}
        if raw:
            return (json.loads(raw) or {}).get("params") or {}
    except (OSError, ValueError):
        pass
    return {}


def read_baseline() -> dict:
    """Read the engine-staged baseline artifact first; fall back to root."""
    for path in BASELINE_PATHS:
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                continue
    return {}


def write_diff(base_sha: str | None) -> None:
    """The source-only diff the publisher ships, against the measured base."""
    if not base_sha:
        pathlib.Path("DIFF.patch").write_bytes(b"")
        return
    diff = subprocess.run(
        ["git", "diff", f"{base_sha}..HEAD", "--", "src", "tests", "hs_connectors"],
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
    rendered = json.dumps(payload)
    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(rendered + "\n")
    tmp_path.replace(out_path)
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


def detect_branch() -> str:
    out = subprocess.run(
        ["git", "symbolic-ref", "--short", "-q", "HEAD"],
        capture_output=True, text=True,
    )
    return out.stdout.strip() if out.returncode == 0 else ""


def ensure_base_branch(requested: str, *, baseline_mode: bool) -> None:
    """Checkout origin/<requested> when baseline starts on a different ref."""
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
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
        )
        if head.returncode != 0 or not head.stdout.strip():
            fail(
                {"error": "cannot resolve HEAD as the base commit"},
                baseline_mode=True,
            )
        return head.stdout.strip()

    detail = read_baseline().get("detail", {})
    base = (detail.get("workload") or {}).get("base_sha") or detail.get("pinned")
    if not base:
        fail(
            {
                "error": "BASELINE.json carries no base_sha; the baseline task "
                         "must run first and record the commit it measured"
            },
            baseline_mode=False,
        )
    return str(base)


def resolve_workload(
    base_sha: str, params: dict, *, baseline_mode: bool
) -> dict:
    anchor_detail = read_baseline().get("detail", {}) if not baseline_mode else {}
    anchor_w = anchor_detail.get("workload") or {}

    model = str(params.get("model") or anchor_w.get("model") or DEFAULT_MODEL)
    if model not in MODEL_PROFILES:
        fail(
            {
                "error": f"model {model!r} is not one this gate measures",
                "accepted": list(MODEL_PROFILES),
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )
    profile = MODEL_PROFILES[model]

    raw_seq = params.get("total_seq_len")
    if raw_seq is None:
        raw_seq = anchor_w.get("total_seq_len")
    try:
        seq_len = int(raw_seq) if raw_seq is not None else DEFAULT_SEQ_LEN
    except (TypeError, ValueError):
        fail(
            {"error": f"total_seq_len {raw_seq!r} is not an integer"},
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )
        seq_len = DEFAULT_SEQ_LEN
    if seq_len not in SEQ_LENS:
        fail(
            {
                "error": f"total_seq_len {seq_len} is not one this gate measures",
                "accepted": list(SEQ_LENS),
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )

    raw_workers = params.get("num_workers")
    if raw_workers is None:
        raw_workers = anchor_w.get("num_workers", anchor_detail.get("num_workers"))
    if raw_workers is None:
        workers = DEFAULT_WORKERS
    else:
        try:
            workers = int(raw_workers)
        except (TypeError, ValueError):
            fail(
                {"error": f"num_workers {raw_workers!r} is not an integer"},
                baseline_mode=baseline_mode,
                base_sha=base_sha,
            )
            workers = DEFAULT_WORKERS
    if workers not in WORKERS:
        fail(
            {
                "error": f"num_workers {workers} is not one this gate measures",
                "accepted": list(WORKERS),
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )

    base_branch = (
        params.get("base_branch")
        or anchor_w.get("base_branch")
        or detect_branch()
        or "main"
    )
    return {
        "base_sha": base_sha,
        "base_branch": str(base_branch),
        "speculator": SPECULATOR_TYPE,
        "model": model,
        "target_layers": profile["target_layers"],
        "gpu_memory_utilization": profile["gpu_mem_util"],
        "pod_memory": profile["pod_memory"],
        "health_timeout_s": profile["health_timeout_s"],
        "dataset": DATASET,
        "total_seq_len": seq_len,
        "max_samples": MAX_SAMPLES,
        "num_workers": workers,
        "n_runs": N_RUNS,
        "gpu_product": GPU_PRODUCT,
        "source": "params" if params else ("anchor" if anchor_w else "defaults"),
    }


def workload_id(w: dict) -> str:
    return "|".join(
        str(w[k])
        for k in (
            "base_sha",
            "speculator",
            "model",
            "total_seq_len",
            "num_workers",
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
) -> dict:
    # activeDeadlineSeconds guarantees the 2-GPU pod cannot leak even on SIGKILL.
    spec: dict = {
        "restartPolicy": "Never",
        "activeDeadlineSeconds": POD_DEADLINE_S,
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


def wait_ready(
    name: str, ns: str, *, baseline_mode: bool, base_sha: str
) -> str:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        out = kubectl(["get", "pod", name, "-n", ns, "-o", "json"])
        status = json.loads(out.stdout)
        if status.get("status", {}).get("phase") == "Failed":
            fail(
                {"error": f"measure pod {name} reached Failed phase"},
                baseline_mode=baseline_mode,
                base_sha=base_sha,
            )
        for cst in status.get("status", {}).get("containerStatuses", []):
            waiting = cst.get("state", {}).get("waiting", {})
            reason = waiting.get("reason", "")
            if reason in ("ImagePullBackOff", "ErrImagePull", "CrashLoopBackOff"):
                fail(
                    {
                        "error": f"measure pod {name}: {reason}",
                        "message": waiting.get("message", ""),
                    },
                    baseline_mode=baseline_mode,
                    base_sha=base_sha,
                )
        for cond in status.get("status", {}).get("conditions", []):
            if cond.get("type") == "Ready" and cond.get("status") == "True":
                return "ready"
        time.sleep(POLL_INTERVAL_S)
    fail(
        {"error": f"measure pod {name} not Ready within {READY_TIMEOUT_S}s"},
        baseline_mode=baseline_mode,
        base_sha=base_sha,
    )
    return "unreachable"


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
        steps.append({
            "step_ms": float(pairs["profile/step_ms"]),
            "fetch_ms": (
                float(pairs["profile/fetch_ms"])
                if "profile/fetch_ms" in pairs
                else None
            ),
            "loss": (
                float(pairs["train/loss"])
                if "train/loss" in pairs
                else None
            ),
            "peak_mem_mb": max(mem_vals) if mem_vals else None,
        })
    return {"steps": steps}


def worst_scaled_diff(a: list[float], b: list[float]) -> float:
    worst = 0.0
    for x, y in zip(a, b):
        scale = ATOL + RTOL * max(abs(x), abs(y))
        worst = max(worst, abs(x - y) / scale)
    return worst


def run_cycle(
    ns: str,
    pod: str,
    run_idx: int,
    workload: dict,
    *,
    baseline_mode: bool,
    base_sha: str,
) -> dict:
    """One full cold cycle: fresh server, fresh data dir, one training epoch."""
    model = workload["model"]
    target_layers = workload["target_layers"]
    seq_len = workload["total_seq_len"]
    workers = workload["num_workers"]
    gpu_mem_util = workload["gpu_memory_utilization"]
    health_timeout_s = workload["health_timeout_s"]
    health_polls = max(120, health_timeout_s // 5)

    def sh(cmd: str, timeout: int | None = CYCLE_TIMEOUT_S):
        return kubectl(
            ["exec", "-n", ns, pod, "--", "sh", "-c", cmd],
            timeout=timeout,
            check=False,
        )

    cold = sh(
        "[ -f /tmp/server.pid ] && kill -TERM -$(cat /tmp/server.pid) >/dev/null 2>&1; "
        f"for i in $(seq 1 20); do curl -sf -m 2 http://localhost:{PORT}/health "
        ">/dev/null 2>&1 || break; sleep 3; done; "
        "[ -f /tmp/server.pid ] && kill -KILL -$(cat /tmp/server.pid) >/dev/null 2>&1; "
        f"curl -sf -m 2 http://localhost:{PORT}/health >/dev/null 2>&1 && echo PORT-STILL-BOUND; "
        "rm -rf /tmp/hs /work/data /tmp/ckpt /tmp/train.log /tmp/server.log; "
        "[ ! -e /tmp/ckpt ] || echo COLD-STATE-FAILED; true",
        timeout=180,
    )
    if b"COLD-STATE-FAILED" in cold.stdout or b"PORT-STILL-BOUND" in cold.stdout:
        diag = sh(
            "cat /tmp/server.pid 2>/dev/null; echo ---; "
            "ps -ef | grep -v grep | grep -E 'launch_vllm|vllm|EngineCore' | head -6; echo ---; "
            "ls /tmp/ckpt 2>/dev/null | head -3; echo ---; "
            f"curl -sf -m 2 http://localhost:{PORT}/health >/dev/null 2>&1 && echo port-answers || echo port-free",
            timeout=60,
        )
        fail(
            {
                "error": f"run {run_idx}: could not clear previous cycle's state",
                "signal": cold.stdout.decode(errors="replace")[-200:],
                "diag": diag.stdout.decode(errors="replace")[-800:],
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )

    server = (
        "cd /work && PYTHONPATH=/work/src:/work/hs_connectors/src CUDA_VISIBLE_DEVICES=0 "
        "VLLM_USE_FLASHINFER_SAMPLER=0 "
        "setsid sh -c 'echo $$ > /tmp/server.pid; exec /opt/vllm/bin/python "
        "scripts/launch_vllm.py "
        f"{model} --target-layer-ids {target_layers} "
        "--hidden-states-path /tmp/hs --hidden-states-backend file -- "
        f"--port {PORT} --enforce-eager --max-model-len {seq_len + 1} "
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
        fail(
            {
                "error": f"run {run_idx}: vLLM server did not become healthy",
                "server_log": health.stdout.decode(errors="replace")[-1500:],
                "stderr": health.stderr.decode(errors="replace")[-1000:],
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )

    # No "| tail" pipe: preserve prepare-data's real exit status under sh -c.
    prep = (
        "cd /work && PYTHONPATH=/work/src:/work/hs_connectors/src "
        "/opt/vllm/bin/python -m speculators prepare-data "
        f"--model {model} --data {DATASET} --output /work/data "
        f"--max-samples {MAX_SAMPLES} --seq-length {seq_len} "
        f"--no-skip-token-freq --render-endpoint http://localhost:{PORT} > /tmp/prep.log 2>&1"
    )
    prep_run = sh(prep)
    if prep_run.returncode != 0:
        prep_log = sh("tail -30 /tmp/prep.log", timeout=60)
        fail(
            {
                "error": f"run {run_idx}: prepare-data exited nonzero",
                "log": prep_log.stdout.decode(errors="replace")[-1500:],
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )
    data_count_proc = sh("find /work/data -type f 2>/dev/null | wc -l", timeout=60)
    try:
        file_count = int(data_count_proc.stdout.decode(errors="replace").strip().splitlines()[-1])
    except (IndexError, ValueError):
        file_count = 0
    if data_count_proc.returncode != 0 or file_count == 0:
        prep_log = sh("tail -20 /tmp/prep.log", timeout=60)
        fail(
            {
                "error": f"run {run_idx}: prepare-data produced no dataset files",
                "file_count": file_count,
                "prep_tail": prep_log.stdout.decode(errors="replace")[-1000:],
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )

    train = (
        "cd /work && PYTHONPATH=/work/src:/work/hs_connectors/src CUDA_VISIBLE_DEVICES=1 "
        "/opt/vllm/bin/python -m speculators train "
        f"--verifier-name-or-path {model} --data-path /work/data "
        f"--vllm-endpoint http://localhost:{PORT}/v1 --save-path /tmp/ckpt "
        f"--epochs {EPOCHS} --lr {LR} --total-seq-len {seq_len} "
        f"--speculator-type {SPECULATOR_TYPE} --log-freq 1 "
        f"--num-workers {workers} "
        f"--hidden-states-backend {HIDDEN_STATES_BACKEND} "
        f"--draft-vocab-size {DRAFT_VOCAB} --on-missing generate "
        f"--target-layer-ids {target_layers} --num-layers {NUM_LAYERS} "
        f"--block-size {BLOCK_SIZE} --max-anchors {MAX_ANCHORS} "
        f"--markov-rank {MARKOV_RANK} --markov-head-type {MARKOV_HEAD_TYPE} "
        "--enable-confidence-head --confidence-head-with-markov "
        f"--loss-fn '{LOSS_FN}' --confidence-head-alpha 1.0 "
        "> /tmp/train.log 2>&1"
    )
    t0 = time.monotonic()
    try:
        train_run = sh(train)
    except subprocess.TimeoutExpired:
        diag = sh(
            "tail -15 /tmp/train.log 2>/dev/null; echo ===SERVER===; "
            "tail -8 /tmp/server.log 2>/dev/null; echo ===PROCS===; "
            "ps -ef | grep -v grep | grep -E 'speculators train|launch_vllm|EngineCore|APIServer' | head -6; "
            "echo ===GPU===; nvidia-smi --query-compute-apps=pid,used_memory --format=csv 2>/dev/null | head -5",
            timeout=60,
        )
        fail(
            {
                "error": f"run {run_idx}: training exceeded {CYCLE_TIMEOUT_S}s",
                "diag": diag.stdout.decode(errors="replace")[-1200:],
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )
    wall_s = time.monotonic() - t0
    if train_run.returncode != 0:
        log = sh("tail -40 /tmp/train.log", timeout=60)
        fail(
            {
                "error": f"run {run_idx}: training exited nonzero",
                "stderr": log.stdout.decode(errors="replace")[-2000:],
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )

    log_out = sh("cat /tmp/train.log", timeout=120)
    log_text = log_out.stdout.decode(errors="replace")
    parsed = parse_train_log(log_text)
    steps = parsed["steps"]
    if len(steps) < MIN_STEPS:
        tail = sh("tail -25 /tmp/train.log", timeout=60)
        fail(
            {
                "error": (
                    f"run {run_idx}: only {len(steps)} logged steps "
                    f"(minimum {MIN_STEPS}) — a shortened epoch is a different workload"
                ),
                "raw_global_step_markers": log_text.count("global_step="),
                "train_log_tail": tail.stdout.decode(errors="replace")[-1500:],
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )

    sh(
        "kill -TERM -$(cat /tmp/server.pid 2>/dev/null) >/dev/null 2>&1; "
        "sleep 5; kill -KILL -$(cat /tmp/server.pid 2>/dev/null) >/dev/null 2>&1; true",
        timeout=60,
    )

    steady = steps[WARMUP_STEPS:]
    if not steady:
        fail(
            {"error": f"run {run_idx}: no steady-state steps after warmup"},
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )
    step_median = statistics.median(s["step_ms"] for s in steady)
    sum_step_s = sum(s["step_ms"] for s in steps) / 1000.0
    if step_median <= 0 or sum_step_s > wall_s * 1.5 + 30.0:
        fail(
            {
                "error": f"run {run_idx}: logged step timing inconsistent with wall clock",
                "step_ms_median": step_median,
                "sum_step_s": round(sum_step_s, 1),
                "wall_s": round(wall_s, 1),
            },
            baseline_mode=baseline_mode,
            base_sha=base_sha,
        )

    fetch_samples = [s["fetch_ms"] for s in steady if s.get("fetch_ms") is not None]
    fetch_median = statistics.median(fetch_samples) if fetch_samples else None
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
        "peak_mem_mb": peak_mb,
        "loss_series": loss_series,
        "logged_steps": len(steps),
        "wall_s": round(wall_s, 1),
        "sum_step_s": round(sum_step_s, 1),
    }


def run(
    image: str,
    pull_secret: str | None,
    base_sha: str,
    baseline_mode: bool,
    workload: dict,
) -> None:
    name = f"spec-online-{uuid.uuid4().hex[:8]}"
    ns = namespace()
    pod_created = False
    try:
        archive = subprocess.run(
            ["git", "archive", "--format=tar", "HEAD"],
            capture_output=True, check=False,
        )
        if archive.returncode != 0:
            fail(
                {
                    "error": "git archive HEAD failed (the gate measures committed state)",
                    "stderr": archive.stderr.decode(errors="replace")[:500],
                },
                baseline_mode=baseline_mode,
                base_sha=base_sha,
            )
        harness = subprocess.run(
            ["git", "show", f"{base_sha}:scripts/launch_vllm.py"],
            capture_output=True, check=False,
        )
        if harness.returncode != 0:
            fail(
                {
                    "error": f"restoring pinned launcher from {base_sha[:12]} failed",
                    "stderr": harness.stderr.decode(errors="replace")[:500],
                },
                baseline_mode=baseline_mode,
                base_sha=base_sha,
            )

        kubectl(
            ["apply", "-f", "-"],
            stdin=json.dumps(
                pod_manifest(name, ns, image, pull_secret, workload["pod_memory"])
            ).encode(),
        )
        pod_created = True
        wait_ready(name, ns, baseline_mode=baseline_mode, base_sha=base_sha)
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
        kubectl([
            "exec", "-n", ns, name, "--", "uv", "pip", "install",
            "--python", "/opt/vllm/bin/python", "-q", "scipy",
        ])
        kubectl([
            "exec", "-n", ns, name, "--", "uv", "pip", "install",
            "--python", "/opt/vllm/bin/python", "-q", "/work",
        ])
        kubectl([
            "exec", "-n", ns, name, "--", "uv", "pip", "install",
            "--python", "/opt/vllm/bin/python", "-q", "-e", "/work/hs_connectors",
        ])

        gpu = kubectl([
            "exec", "-n", ns, name, "--", "sh", "-c",
            "nvidia-smi --query-gpu=name --format=csv,noheader | head -1",
        ])
        gpu_name = gpu.stdout.decode(errors="replace").strip()
        if GPU_NAME_SUBSTR not in gpu_name:
            fail(
                {"error": f"measure pod GPU is not {GPU_NAME_SUBSTR}", "gpu": gpu_name},
                baseline_mode=baseline_mode,
                base_sha=base_sha,
            )

        workers = workload["num_workers"]
        cycles = [
            run_cycle(
                ns, name, i, workload,
                baseline_mode=baseline_mode, base_sha=base_sha,
            )
            for i in range(N_RUNS)
        ]
        medians = [c["step_ms_median"] for c in cycles]
        tree_stat = statistics.median(medians)
        peak_mb = max(
            (c["peak_mem_mb"] for c in cycles if c["peak_mem_mb"] is not None),
            default=None,
        )
        git_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
        ).stdout.strip()[:12]

        if baseline_mode:
            if any(len(c["loss_series"]) < MIN_STEPS for c in cycles):
                fail(
                    {
                        "error": "baseline cycles did not produce enough train/loss values for equivalence calibration",
                        "loss_counts": [len(c["loss_series"]) for c in cycles],
                    },
                    baseline_mode=True,
                    base_sha=base_sha,
                )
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
                        "loss_series": [c["loss_series"][:60] for c in cycles[:2]],
                        "runs": len(cycles),
                        "logged_steps": cycles[0]["logged_steps"],
                        "fetch_frac": cycles[0]["fetch_frac"],
                        "wall_s": [c["wall_s"] for c in cycles],
                        "sum_step_s": [c["sum_step_s"] for c in cycles],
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
        run_medians = anchor.get("run_medians", [])
        noise_floor = anchor.get("noise_floor")
        if not run_medians or noise_floor is None:
            fail(
                {
                    "error": "BASELINE.json carries no run medians; the online "
                             "anchor needs its sampling evidence"
                },
                baseline_mode=False,
                base_sha=base_sha,
            )
        baseline_peak = anchor.get("peak_mem_mb")

        # Equivalence: every candidate cycle must log at least MIN_STEPS loss
        # values and stay within K_DRIFT x baseline run-to-run drift.
        series = anchor.get("loss_series", [])
        if len(series) < 2 or not series[0] or not series[1]:
            fail(
                {"error": "BASELINE.json carries no drift pair for equivalence band"},
                baseline_mode=False,
                base_sha=base_sha,
            )
        drift = worst_scaled_diff(series[0], series[1])
        band = max(1.0, K_DRIFT * drift)
        cand_diffs = []
        compared_min = None
        for idx, cycle in enumerate(cycles):
            cand_series = cycle["loss_series"]
            if len(cand_series) < MIN_STEPS:
                fail(
                    {
                        "error": (
                            f"cycle {idx}: only {len(cand_series)} train/loss "
                            f"values logged (minimum {MIN_STEPS})"
                        ),
                        "note": "cannot verify numerical equivalence without loss logs",
                    },
                    baseline_mode=False,
                    base_sha=base_sha,
                )
            compared = min(len(cand_series), len(series[0]))
            compared_min = compared if compared_min is None else min(compared_min, compared)
            cand_diffs.append(worst_scaled_diff(cand_series, series[0]))
        worst_cand_diff = max(cand_diffs)
        equiv = {
            "pass": worst_cand_diff <= band,
            "baseline_drift": round(drift, 3),
            "candidate_diff": round(worst_cand_diff, 3),
            "cycle_diffs": [round(d, 3) for d in cand_diffs],
            "band": round(band, 3),
            "compared_values": compared_min or 0,
        }
        if worst_cand_diff > band:
            fail(
                {
                    "error": "candidate is not numerically equivalent to the pinned tree",
                    "equivalence": equiv,
                    "note": "a semantics change, not an optimization: the training "
                            "function itself moved",
                },
                baseline_mode=False,
                base_sha=base_sha,
            )

        if (
            baseline_peak is not None
            and peak_mb is not None
            and peak_mb > baseline_peak * 1.10
        ):
            fail(
                {
                    "error": "candidate grows peak memory beyond the 10% guardrail",
                    "baseline_peak_mb": baseline_peak,
                    "candidate_peak_mb": peak_mb,
                },
                baseline_mode=False,
                base_sha=base_sha,
            )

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
            "fetch_frac": cycles[0]["fetch_frac"],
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


def main() -> None:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="measure HEAD as the baseline anchor: no equivalence probe, "
             "no anchor read, score 0",
    )
    args = parser.parse_args()
    params = load_params()
    if args.baseline:
        preflight_post(params)
    image = os.environ.get("SPEC_SANDBOX_IMAGE") or DEFAULT_IMAGE
    # crucible-pull by default: anonymous ghcr pulls fail intermittently from
    # nodes without a cached copy of the bench image.
    pull_secret = os.environ.get("SPEC_PULL_SECRET") or "crucible-pull"
    base_sha = resolve_base(args.baseline, params)
    workload = resolve_workload(base_sha, params, baseline_mode=args.baseline)
    print(
        f"gate: workload {workload_id(workload)} (from {workload['source']})",
        file=sys.stderr,
    )
    run(
        image,
        pull_secret,
        base_sha,
        baseline_mode=args.baseline,
        workload=workload,
    )


if __name__ == "__main__":
    main()
