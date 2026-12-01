#!/usr/bin/env bash
set -euo pipefail
# The pack's GitHub/Slack writer, armed by post=on. With post=off (default)
# it renders REPORT.md with the full online measurement, noise floor, bench
# round history, and diff summary without pushing branches, opening PRs, or
# notifying Slack.

CRED=""
PR_BODY_FILE=""
BODY_FILE=""
SLACK_FILE=""
BENCH_TABLE_FILE=""
STAGE_TABLE_FILE=""
VARS_FILE=""
cleanup() {
    rm -f ${CRED:+"$CRED"} ${PR_BODY_FILE:+"$PR_BODY_FILE"} ${BODY_FILE:+"$BODY_FILE"} ${SLACK_FILE:+"$SLACK_FILE"} ${BENCH_TABLE_FILE:+"$BENCH_TABLE_FILE"} ${STAGE_TABLE_FILE:+"$STAGE_TABLE_FILE"} ${VARS_FILE:+"$VARS_FILE"}
}
trap cleanup EXIT

eval "$(python3 - <<'EOF'
import json, os, shlex
path = os.environ.get("CRUCIBLE_INPUTS_FILE")
data = {}
if path and os.path.exists(path):
    data = json.load(open(path)) or {}
params = data.get("params") or {}
bank = data.get("bank") or {}
print("POST=" + shlex.quote(str(params.get("post", "off"))))
print("UPSTREAM=" + shlex.quote(str(params.get("upstream", "vllm-project/speculators"))))
print("FORK=" + shlex.quote(str(params.get("fork", "speculatorsbot/speculators"))))
print("BANK_BRANCH=" + shlex.quote(str(bank.get("bank_branch", "none"))))
print("BANK_COMMITS=" + shlex.quote(str(bank.get("bank_commits", "0"))))
EOF
)"

RUN="${CRUCIBLE_RUN_DISPLAY_NAME:-unknown}"
SIGN_NAME="${GIT_SIGNOFF_NAME:-${FORK%%/*}}"
SIGN_EMAIL="${GIT_SIGNOFF_EMAIL:-306213487+speculatorsbot@users.noreply.github.com}"

BASELINE_JSON="inputs/baseline/BASELINE.json"
[ -f "$BASELINE_JSON" ] || BASELINE_JSON="BASELINE.json"
BENCH_JSON="inputs/bench/BENCH.json"
[ -f "$BENCH_JSON" ] || BENCH_JSON="BENCH.json"
MEASURE_JSON="inputs/measure/MEASURE.json"
[ -f "$MEASURE_JSON" ] || MEASURE_JSON="MEASURE.json"
RESULT_MD="inputs/optimize/RESULT.md"
[ -f "$RESULT_MD" ] || RESULT_MD="RESULT.md"

# $1 url, $2 optional JSON body file; the token rides stdin, never argv.
github_api() {
    {
        printf 'url = "%s"\n' "$1"
        printf 'header = "Accept: application/vnd.github+json"\n'
        printf 'header = "Authorization: Bearer %s"\n' "$GITHUB_PUSH_TOKEN"
        printf 'silent\nshow-error\nretry = 3\nmax-time = 30\nwrite-out = "\\n%%{http_code}"\n'
        if [ -n "${2:-}" ]; then
            printf 'request = "POST"\nheader = "Content-Type: application/json"\ndata = "@%s"\n' "$2"
        fi
    } | curl --config -
}

# $1 JSON body file; webhook URL rides stdin, never argv.
slack_post() {
    {
        printf 'url = "%s"\n' "$SLACK_WEBHOOK_URL"
        printf 'request = "POST"\nheader = "Content-Type: application/json"\n'
        printf 'data = "@%s"\n' "$1"
        printf 'silent\nshow-error\nfail\nmax-time = 20\n'
    } | curl --config - >/dev/null
}

emit() {
    python3 - "$1" "${STATUS_LINE:-}" "$2" <<'EOF'
import json, sys
print(json.dumps({
    "pr_url": sys.argv[1],
    "publish_status": sys.argv[2],
    "publish_error": sys.argv[3],
}))
EOF
}

BENCH_TABLE_FILE=$(mktemp)
STAGE_TABLE_FILE=$(mktemp)
VARS_FILE=$(mktemp)

python3 - "$BASELINE_JSON" "$MEASURE_JSON" "$BENCH_JSON" "$BENCH_TABLE_FILE" "$STAGE_TABLE_FILE" > "$VARS_FILE" <<'EOF'
import json, os, shlex, sys

def load(p):
    if p and os.path.exists(p):
        try:
            return json.load(open(p)) or {}
        except (OSError, ValueError):
            pass
    return {}

b = load(sys.argv[1])
m = load(sys.argv[2])
bn = load(sys.argv[3])
bench_table_path = sys.argv[4]
stage_table_path = sys.argv[5]

bd = b.get("detail") or {}
md = m.get("detail") or {}
bw = bd.get("workload") or {}
mw = md.get("workload") or bw

def fmt(v, ndigits=2):
    return f"{v:.{ndigits}f}" if isinstance(v, (int, float)) else "n/a"

def fmt_delta(v, ndigits=1):
    if isinstance(v, (int, float)):
        sign = "+" if v > 0 else ""
        return f"{sign}{v:.{ndigits}f}"
    return "n/a"

def fmt_list(vals):
    if isinstance(vals, list) and vals:
        return "[" + ", ".join(f"{v:.2f}" if isinstance(v, (int, float)) else str(v) for v in vals) + "]"
    return "n/a"

history = bn.get("history") if isinstance(bn.get("history"), list) else []
if history:
    rows = [
        "| Round | Commit | Status | Kept | step_ms | Δ vs baseline | Summary |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for h in history:
        rnd = h.get("round", "?")
        sha = str(h.get("sha") or "")[:7]
        st = str(h.get("status") or "")
        kept = "yes" if h.get("kept") else "no"
        ms = fmt(h.get("step_ms_median"), 2)
        d_base = h.get("delta_vs_baseline_ms")
        delta = f"{-d_base:+.2f} ms" if isinstance(d_base, (int, float)) else "n/a"
        summ = str(h.get("summary") or h.get("error") or "").replace("|", "/").replace("\n", " ")[:120]
        rows.append(f"| {rnd} | `{sha}` | {st} | {kept} | {ms} | {delta} | {summ} |")
    open(bench_table_path, "w").write("\n".join(rows) + "\n")

b_stages = bd.get("stage_ms_median") or {}
m_stages = md.get("stage_ms_median") or {}
stage_keys = sorted(set(b_stages) | set(m_stages))
if stage_keys:
    srows = [
        "| Stage | Baseline (ms) | Candidate (ms) | Delta (ms) |",
        "| --- | --- | --- | --- |",
    ]
    for k in stage_keys:
        bv = b_stages.get(k)
        mv = m_stages.get(k)
        dv = (mv - bv) if isinstance(bv, (int, float)) and isinstance(mv, (int, float)) else None
        bv_s = fmt(bv, 2)
        mv_s = fmt(mv, 2)
        dv_s = fmt_delta(dv, 2)
        srows.append(f"| `{k}` | {bv_s} | {mv_s} | {dv_s} |")
    open(stage_table_path, "w").write("\n".join(srows) + "\n")

eq = md.get("equivalence") or {}
if isinstance(eq, dict) and "pass" in eq:
    eq_str = f"{'pass' if eq['pass'] else 'fail'} (diff {eq.get('candidate_diff')} <= band {eq.get('band')})"
elif eq:
    eq_str = f"diff {eq.get('candidate_diff')} vs band {eq.get('band')}"
else:
    eq_str = "n/a"

out = {
    "BASE": str(bw.get("base_sha") or bd.get("pinned") or ""),
    "BASE_BRANCH": str(bw.get("base_branch") or "main"),
    "SPEC": str(mw.get("speculator") or "dspark"),
    "MODEL": str(mw.get("model") or "Qwen/Qwen3-0.6B"),
    "TARGET_LAYERS": str(mw.get("target_layers") or "2 14 25"),
    "GPU_MEM_UTIL": str(mw.get("gpu_memory_utilization") or "0.5"),
    "SEQ": str(mw.get("total_seq_len") or "512"),
    "MAX_MODEL_LEN": str(int(mw.get("total_seq_len") or 512) + 1),
    "NUM_WORKERS": str(mw.get("num_workers") if mw.get("num_workers") is not None else bd.get("num_workers", "12")),
    "N_RUNS": str(mw.get("n_runs") or bd.get("runs") or "3"),
    "VALID": "true" if m.get("valid") is True else "false",
    "SCORE": str(m.get("score") if m.get("score") is not None else "0"),
    "BASE_STEP": fmt(bd.get("step_ms_median"), 2),
    "FINAL_STEP": fmt(md.get("step_ms_median"), 2),
    "MS_SAVED": fmt(md.get("ms_saved"), 3),
    "BASE_MEDIANS": fmt_list(bd.get("run_medians")),
    "CAND_MEDIANS": fmt_list(md.get("run_medians")),
    "NOISE_FLOOR": fmt(bd.get("noise_floor"), 3),
    "CAND_SPREAD": fmt(md.get("candidate_spread"), 3),
    "TOTAL_FLOOR": fmt(md.get("floor"), 3),
    "BASE_PEAK": fmt(bd.get("peak_mem_mb"), 1),
    "FINAL_PEAK": fmt(md.get("peak_mem_mb"), 1),
    "PEAK_DELTA": fmt_delta(md.get("peak_mb_delta"), 1),
    "EQUIV": eq_str,
    "MEASURE_NOTE": str(md.get("error") or md.get("note") or ""),
}
for k, v in out.items():
    print(f"{k}={shlex.quote(v)}")
EOF
source "$VARS_FILE"

RESULT_BODY=""
if [ -s "$RESULT_MD" ]; then
    RESULT_BODY=$(cat "$RESULT_MD")
fi

PR_URL=""
STATUS_LINE=""
write_report() {
    {
        echo "# Speculators online optimization report"
        echo
        echo "- **Run:** \`${RUN}\`"
        echo "- **Workload:** \`${SPEC}\` online over \`${MODEL}\`, \`total_seq_len=${SEQ}\`, \`num_workers=${NUM_WORKERS}\`, \`n_runs=${N_RUNS}\`, base \`${BASE_BRANCH}\` (\`${BASE:0:12}\`)"
        echo "- **Measure valid:** \`${VALID}\`${MEASURE_NOTE:+ (${MEASURE_NOTE})}"
        echo "- **Noise floor:** baseline spread \`${NOISE_FLOOR} ms\`, candidate spread \`${CAND_SPREAD} ms\`, combined floor \`${TOTAL_FLOOR} ms\`"
        echo "- **Equivalence:** \`${EQUIV}\`"
        echo "- **Bank:** branch \`${BANK_BRANCH}\` (${BANK_COMMITS} commits)"
        echo "- **Publish:** ${STATUS_LINE}"
        if [ -n "$PR_URL" ]; then
            echo "- **Draft PR:** ${PR_URL}"
        fi
        echo
        echo "## Measurement"
        echo
        echo "| Metric | Baseline (\`${BASE:0:7}\`) | Candidate | Delta |"
        echo "| --- | --- | --- | --- |"
        echo "| step_ms (median of medians) | ${BASE_STEP} (${BASE_MEDIANS}) | **${FINAL_STEP}** (${CAND_MEDIANS}) | **-${MS_SAVED} ms** |"
        echo "| peak_mem_mb | ${BASE_PEAK} | ${FINAL_PEAK} | ${PEAK_DELTA} MB |"
        if [ -s "$STAGE_TABLE_FILE" ]; then
            echo
            echo "## Stage breakdown"
            echo
            cat "$STAGE_TABLE_FILE"
        fi
        if [ -s "$BENCH_TABLE_FILE" ]; then
            echo
            echo "## Bench rounds"
            echo
            cat "$BENCH_TABLE_FILE"
        fi
        if [ -n "$RESULT_BODY" ]; then
            echo
            echo "## Candidate summary"
            echo
            printf '%s\n' "$RESULT_BODY"
        fi
    } > REPORT.md
}

# Delivery is not an enforcement path: any unexpected failure records its stage
# without leaking commands or secrets, writes REPORT.md, and exits cleanly.
STAGE="startup"
on_err() {
    STATUS_LINE="failed during ${STAGE}"
    write_report
    emit "" "$STAGE"
    exit 0
}
trap on_err ERR

if [ "$VALID" != "true" ]; then
    STATUS_LINE="skipped (measure invalid${MEASURE_NOTE:+: $MEASURE_NOTE})"
    write_report
    emit "" ""
    exit 0
fi

HAS_SAVING=$(python3 - "$SCORE" <<'EOF'
import sys
try:
    print("yes" if float(sys.argv[1]) > 0 else "no")
except ValueError:
    print("no")
EOF
)
if [ "$HAS_SAVING" != "yes" ]; then
    STATUS_LINE="skipped (${MEASURE_NOTE:-no saving above noise floor})"
    write_report
    emit "" ""
    exit 0
fi

if [ -z "$BASE" ]; then
    STATUS_LINE="skipped (missing base_sha in BASELINE.json)"
    write_report
    emit "" "no-base"
    exit 0
fi

# Extract only src/, tests/, and hs_connectors/ so workspace scaffolding never ships.
CLEAN=/tmp/clean.patch
git diff "${BASE}..HEAD" -- src tests hs_connectors > "$CLEAN"
FILES_CHANGED=$(grep -c '^diff --git' "$CLEAN" || true)
if [ "$FILES_CHANGED" -eq 0 ]; then
    STATUS_LINE="skipped (no changes under src/, tests/, or hs_connectors/)"
    write_report
    emit "" ""
    exit 0
fi

if [ "$POST" != "on" ]; then
    STATUS_LINE="draft-only (post=off; ${FILES_CHANGED} files changed)"
    write_report
    emit "" ""
    exit 0
fi

if [ -z "${GITHUB_PUSH_TOKEN:-}" ]; then
    echo "publish: GITHUB_PUSH_TOKEN is unset; the launch must bind github-push" >&2
    STATUS_LINE="refused (GITHUB_PUSH_TOKEN unset)"
    write_report
    emit "" "no-token"
    exit 0
fi

# Verify token identity and push access on the target fork before any write.
STAGE="auth-check"
user_resp=$(github_api "https://api.github.com/user" 2>&1 || true)
user_code=$(printf '%s' "$user_resp" | tail -1)
eval "$(printf '%s' "$user_resp" | sed '$d' | python3 -c '
import json, shlex, sys
try:
    d = json.load(sys.stdin)
except Exception:
    d = {}
print("actor=" + shlex.quote(str(d.get("login") or "")))
print("actor_id=" + shlex.quote(str(d.get("id") or "")))
')"
if [ "$user_code" != "200" ] || [ -z "$actor" ]; then
    echo "publish: GITHUB_PUSH_TOKEN rejected by /user (HTTP ${user_code})" >&2
    STATUS_LINE="refused (invalid GITHUB_PUSH_TOKEN, HTTP ${user_code})"
    write_report
    emit "" "auth-check"
    exit 0
fi
SIGN_NAME="${GIT_SIGNOFF_NAME:-${actor}}"
if [ -z "${GIT_SIGNOFF_EMAIL:-}" ] && [ -n "$actor_id" ]; then
    SIGN_EMAIL="${actor_id}+${actor}@users.noreply.github.com"
fi

fork_resp=$(github_api "https://api.github.com/repos/${FORK}" 2>&1 || true)
fork_code=$(printf '%s' "$fork_resp" | tail -1)
can_push=$(printf '%s' "$fork_resp" | sed '$d' \
    | python3 -c 'import json,sys; print("yes" if (json.load(sys.stdin).get("permissions") or {}).get("push") else "no")' 2>/dev/null \
    || echo "no")
if [ "$fork_code" != "200" ] || [ "$can_push" != "yes" ]; then
    echo "publish: token actor '${actor}' lacks push access to ${FORK} (HTTP ${fork_code})" >&2
    STATUS_LINE="refused (actor ${actor} cannot push to ${FORK})"
    write_report
    emit "" "auth-check"
    exit 0
fi

if [ -n "$RESULT_BODY" ]; then
    SUMMARY_BODY="$RESULT_BODY"
else
    SUMMARY_BODY=$(git log --reverse --format='- **%s**' "${BASE}..HEAD")
fi

# Verify the measured base belongs to the PR target branch before rewriting HEAD.
STAGE="base-check"
if ! git merge-base --is-ancestor "$BASE" "origin/${BASE_BRANCH}" 2>/dev/null; then
    echo "publish: ${BASE:0:12} is not an ancestor of origin/${BASE_BRANCH}" >&2
    STATUS_LINE="refused (measured base ${BASE:0:12} is not on ${BASE_BRANCH})"
    write_report
    emit "" "base-mismatch"
    exit 0
fi

export GIT_COMMITTER_NAME="$SIGN_NAME" GIT_COMMITTER_EMAIL="$SIGN_EMAIL"
export GIT_AUTHOR_NAME="$SIGN_NAME" GIT_AUTHOR_EMAIL="$SIGN_EMAIL"
BRANCH="crucible/speculators-online-$(git rev-parse --short HEAD)"

STAGE="rebase"
echo "publish: rebasing to ${BRANCH} off ${BASE}" >&2
git checkout -q -B "$BRANCH" "$BASE"
STAGE="apply"
git apply "$CLEAN"
for d in src tests hs_connectors; do
    [ -e "$d" ] && git add "$d"
done
STAGE="commit"
git commit -q --signoff -m "Online training-step throughput optimizations from crucible

Source-only diff of the run's verified winners; the per-round bench
history and noise-floored measurement table are in the PR body."

STAGE="push"
CRED=$(mktemp)
chmod 600 "$CRED"
printf 'https://x-access-token:%s@github.com\n' "$GITHUB_PUSH_TOKEN" > "$CRED"
echo "publish: pushing ${BRANCH} to ${FORK}" >&2
if ! PUSH_OUT=$(git -c credential.helper= -c "credential.helper=store --file=${CRED}" push -q --force-with-lease \
        "https://github.com/${FORK}.git" "${BRANCH}:${BRANCH}" 2>&1); then
    rm -f "$CRED"
    CRED=""
    REASON=$(printf '%s' "$PUSH_OUT" | tr '\n' ' ' | cut -c1-180)
    echo "publish: push failed: ${REASON}" >&2
    STATUS_LINE="push failed (${REASON})"
    write_report
    emit "" "push"
    exit 0
fi
rm -f "$CRED"
CRED=""

STAGE="open-pr"
PR_BODY_FILE=$(mktemp)
{
    cat <<PRBODY
## Summary

${SUMMARY_BODY}

## Measurement

Frozen online workload (vLLM serving \`${MODEL}\`, target layers \`${TARGET_LAYERS}\`,
\`${SPEC}\` trainer streaming hidden states, 50-sample pretokenized CI set,
\`total_seq_len\` ${SEQ}, \`num_workers\` ${NUM_WORKERS}, single epoch,
2× H100 80GB). Each tree sampled as ${N_RUNS} full cold cycles; the statistic
is the median of per-run \`step_ms\` medians; savings must exceed the combined
baseline + candidate spread (\`${TOTAL_FLOOR} ms\`):

| Metric | baseline (\`${BASE:0:7}\`) | this PR | delta |
| --- | --- | --- | --- |
| step_ms (median of medians) | ${BASE_STEP} (${BASE_MEDIANS}) | **${FINAL_STEP}** (${CAND_MEDIANS}) | **-${MS_SAVED} ms** |
| peak_mem_mb | ${BASE_PEAK} | ${FINAL_PEAK} | ${PEAK_DELTA} MB |

Equivalence: \`${EQUIV}\`.
PRBODY
    if [ -s "$STAGE_TABLE_FILE" ]; then
        echo
        echo "### Stage breakdown"
        echo
        cat "$STAGE_TABLE_FILE"
    fi
    if [ -s "$BENCH_TABLE_FILE" ]; then
        echo
        echo "### Bench rounds"
        echo
        cat "$BENCH_TABLE_FILE"
    fi
    cat <<PRBODY

## Run provenance

Produced by an automated optimization playbook (crucible run \`${RUN}\`),
scored by a frozen external gate that constructs the workload from its own
constants, restores \`scripts/launch_vllm.py\`, and checks the loss series
against the pinned tree's run-to-run drift.

Reproduce one cold cycle with:

\`\`\`sh
python scripts/launch_vllm.py ${MODEL} --target-layer-ids ${TARGET_LAYERS} \\
  --hidden-states-path /tmp/hs -- --port 8321 --enforce-eager \\
  --max-model-len ${MAX_MODEL_LEN} --gpu-memory-utilization ${GPU_MEM_UTIL} &
python -m speculators prepare-data --model ${MODEL} \\
  --data hf:inference-optimization/speculators-ci-datasets:smoke_regen \\
  --output ./data --max-samples 50 --seq-length ${SEQ} \\
  --no-skip-token-freq --render-endpoint http://localhost:8321
python -m speculators train --verifier-name-or-path ${MODEL} \\
  --data-path ./data --vllm-endpoint http://localhost:8321/v1 \\
  --save-path ./ckpt --epochs 1 --lr 3e-4 --total-seq-len ${SEQ} \\
  --speculator-type ${SPEC} --log-freq 1 --num-workers ${NUM_WORKERS} \\
  --hidden-states-backend file --draft-vocab-size 8192 \\
  --on-missing generate --target-layer-ids ${TARGET_LAYERS} --num-layers 3 \\
  --block-size 8 --max-anchors 3072 --markov-rank 256 \\
  --markov-head-type vanilla --enable-confidence-head \\
  --confidence-head-with-markov --loss-fn '{"ce": 0.1, "tv": 0.9}' \\
  --confidence-head-alpha 1.0
\`\`\`
PRBODY
} > "$PR_BODY_FILE"

BODY_FILE=$(mktemp)
python3 - \
    "[Crucible] ${SPEC} online training step on ${MODEL}: -${MS_SAVED} ms/step" \
    "${FORK%%/*}:${BRANCH}" \
    "${BASE_BRANCH}" \
    "$PR_BODY_FILE" > "$BODY_FILE" <<'EOF'
import json, sys
print(json.dumps({
    "title": sys.argv[1],
    "head": sys.argv[2],
    "base": sys.argv[3],
    "draft": True,
    "body": open(sys.argv[4]).read(),
}))
EOF

api_resp=$(github_api "https://api.github.com/repos/${UPSTREAM}/pulls" "$BODY_FILE" 2>&1 || true)
api_code=$(printf '%s' "$api_resp" | tail -1)
api_body=$(printf '%s' "$api_resp" | sed '$d')
PR_URL=$(printf '%s' "$api_body" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin).get("html_url") or "")' 2>/dev/null \
    || echo "")

if [ "$api_code" -lt 200 ] 2>/dev/null || [ "$api_code" -ge 300 ] 2>/dev/null || [ -z "$PR_URL" ]; then
    REASON=$(printf '%s' "$api_body" \
        | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d.get("errors") or [{}])[0].get("message") or d.get("message") or "unknown")' 2>/dev/null \
        || echo "HTTP ${api_code}")
    echo "publish: opening the PR failed: ${REASON} (HTTP ${api_code})" >&2
    STATUS_LINE="branch pushed (${BRANCH}), PR failed (${REASON})"
    write_report
    emit "" "open-pr"
    exit 0
fi

if [ -n "${SLACK_WEBHOOK_URL:-}" ]; then
    SLACK_FILE=$(mktemp)
    SUMMARY="[Crucible] ${SPEC} online training-step: -${MS_SAVED} ms/step (step_ms ${BASE_STEP} -> ${FINAL_STEP}, floor ${TOTAL_FLOOR} ms, peak_mb ${PEAK_DELTA}) — ${FILES_CHANGED} files changed · run ${RUN}
Draft PR: ${PR_URL}"
    python3 - "$SUMMARY" > "$SLACK_FILE" <<'EOF'
import json, sys
print(json.dumps({"text": sys.argv[1]}))
EOF
    slack_post "$SLACK_FILE" || echo "publish: slack notification failed (non-fatal)" >&2
fi

STATUS_LINE="draft PR opened (${FILES_CHANGED} files changed, actor ${actor})"
write_report
emit "$PR_URL" ""
