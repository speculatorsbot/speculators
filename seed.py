#!/usr/bin/env python3
"""Build one seed image via buildit with scipy, pytest, editable /work, and
frozen /bench/{bench_runner,launch_vllm}.py, then push it for Kueue climb Jobs.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import time

# Public base image pullable by buildit builder pods in crucible-builds
# (ValidatingAdmissionPolicy restricts builder imagePullSecrets to default-dockercfg-*).
PUBLIC_BASE_IMAGE = "quay.io/crucible-ai/sandbox-vllm-latest-nm-opencode:latest"
BUILDER_REGISTRY = "image-registry.openshift-image-registry.svc:5000/crucible-builds/buildit"
POLL_SECONDS = 15


def buildit(*args: str) -> dict[str, object]:
    done = subprocess.run(["buildit", *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    lines = done.stdout.strip().splitlines()
    reply = json.loads(lines[-1]) if lines else {}
    if done.returncode != 0:
        sys.exit(f"buildit {args[0]} failed: {json.dumps(reply)} {done.stderr.strip()[:400]}")
    return reply


def build_and_wait(*args: str) -> tuple[str, dict[str, object]]:
    build_id = str(buildit("build", *args, "--no-wait")["build_id"])
    started = time.monotonic()
    last = ""
    reply: dict[str, object] = {}
    while True:
        reply = buildit("status", build_id)
        tail = [line for line in str(reply.get("log_tail", "")).splitlines() if line.strip()]
        newest = tail[-1].strip() if tail else ""
        if newest and newest != last:
            print(f"[{round(time.monotonic() - started):>4}s] {newest[:200]}", file=sys.stderr, flush=True)
            last = newest
        if reply.get("status") != "running":
            break
        time.sleep(POLL_SECONDS)
    if reply.get("status") != "succeeded":
        tail = [line for line in str(reply.get("log_tail", "")).splitlines() if line.strip()]
        print("\n".join(tail[-40:]), file=sys.stderr, flush=True)
        sys.exit(f"build {build_id} ended {reply.get('status')}: exit {reply.get('exit')}")
    return build_id, reply


def resolve_base_sha() -> str:
    for path in (pathlib.Path("inputs/baseline/BASELINE.json"), pathlib.Path("BASELINE.json")):
        if path.exists():
            detail = json.loads(path.read_text()).get("detail") or {}
            base = (detail.get("workload") or {}).get("base_sha") or detail.get("pinned")
            if base:
                return str(base)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    base_sha = resolve_base_sha()
    ctx = pathlib.Path("seed-build")
    if ctx.exists():
        shutil.rmtree(ctx)
    try:
        (ctx / "repo").mkdir(parents=True)
        archive = subprocess.run(
            ["git", "archive", "--format=tar", base_sha],
            capture_output=True, check=True,
        )
        subprocess.run(
            ["tar", "-x", "-C", str(ctx / "repo")],
            input=archive.stdout, check=True,
        )
        scripts_archive = subprocess.run(
            ["git", "archive", "--format=tar", base_sha, "--", "scripts"],
            capture_output=True, check=True,
        )
        (ctx / "bench-scripts").mkdir(parents=True)
        subprocess.run(
            ["tar", "-x", "-C", str(ctx / "bench-scripts")],
            input=scripts_archive.stdout, check=True,
        )
        shutil.copy2("Dockerfile.seed", ctx / "Dockerfile")
        shutil.copy2("bench_runner.py", ctx / "bench_runner.py")

        t0 = time.monotonic()
        build_id, status = build_and_wait(
            "-c", str(ctx),
            "-f", "Dockerfile",
            "--build-arg", f"BASE={PUBLIC_BASE_IMAGE}",
            "--timeout", "1800",
        )
        build_seconds = round(time.monotonic() - t0)
        pushed = buildit("push", build_id)
        push_seconds = max(0, round(time.monotonic() - t0) - build_seconds)
        seed_image = str(pushed["image"])
        digest = seed_image.split("@", 1)[1]
        internal = str(status.get("image") or "")
        seed_base = internal if "@" in internal else f"{BUILDER_REGISTRY}@{digest}"

        print(json.dumps({
            "seed_image": seed_image,
            "seed_base": seed_base,
            "seed_build_id": build_id,
            "seed_build_seconds": build_seconds,
            "seed_push_seconds": push_seconds,
        }), flush=True)
    finally:
        if ctx.exists():
            shutil.rmtree(ctx, ignore_errors=True)


if __name__ == "__main__":
    main()
