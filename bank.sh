#!/usr/bin/env bash
# No -e: this task's contract is that it cannot fail. It exists to preserve
# the run's git history before downstream gates or publish run.
set -uo pipefail

CRED=""
cleanup() {
    [ -n "$CRED" ] && rm -f "$CRED"
}
trap cleanup EXIT

emit() {
    python3 - "$1" "$2" "$3" <<'EOF'
import json, sys
print(json.dumps({
    "bank_branch": sys.argv[1],
    "bank_commits": int(sys.argv[2]),
    "bank_error": sys.argv[3],
}))
EOF
}

eval "$(python3 - <<'EOF'
import json, os, shlex
path = os.environ.get("CRUCIBLE_INPUTS_FILE")
params = {}
if path and os.path.exists(path):
    params = (json.load(open(path)) or {}).get("params") or {}
print("POST=" + shlex.quote(str(params.get("post", "off"))))
print("FORK=" + shlex.quote(str(params.get("fork", "speculatorsbot/speculators"))))
EOF
)"

BASELINE_JSON="inputs/baseline/BASELINE.json"
[ -f "$BASELINE_JSON" ] || BASELINE_JSON="BASELINE.json"
BASE=$(python3 - "$BASELINE_JSON" <<'EOF' 2>/dev/null || true
import json, sys
d = json.load(open(sys.argv[1])).get("detail") or {}
print((d.get("workload") or {}).get("base_sha") or d.get("pinned") or "")
EOF
)

if [ -z "$BASE" ]; then
    echo "bank: no base_sha in ${BASELINE_JSON}; nothing to bank against" >&2
    : > RUN.bundle
    emit "none" 0 "no-base"
    exit 0
fi

BRANCH="crucible/bank/$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)"
# Keeps the run's commits reachable after publish.sh rewinds HEAD to BASE.
git branch -f "$BRANCH" HEAD >/dev/null 2>&1

COMMITS=$(git rev-list --count "${BASE}..${BRANCH}" 2>/dev/null || echo 0)
if ! git bundle create RUN.bundle "${BASE}..${BRANCH}" >/dev/null 2>&1; then
    : > RUN.bundle
fi

PUSHED="none"
PUSH_ERR="none"
if [ "$COMMITS" -eq 0 ]; then
    PUSH_ERR="no-commits"
    echo "bank: no commits beyond the pinned base; nothing to bank" >&2
elif [ "$POST" != "on" ]; then
    PUSH_ERR="post-off"
    echo "bank: post=off; RUN.bundle captured without pushing to ${FORK}" >&2
elif [ -z "${GITHUB_PUSH_TOKEN:-}" ]; then
    PUSH_ERR="no-token"
    echo "bank: GITHUB_PUSH_TOKEN is unset; RUN.bundle is the only copy" >&2
else
    CRED=$(mktemp)
    chmod 600 "$CRED"
    printf 'https://x-access-token:%s@github.com\n' "$GITHUB_PUSH_TOKEN" > "$CRED"
    echo "bank: pushing ${BRANCH} to ${FORK}" >&2
    PUSH_OUT=$(git -c credential.helper= -c "credential.helper=store --file=${CRED}" push -q \
        "https://github.com/${FORK}.git" "${BRANCH}:${BRANCH}" 2>&1)
    PUSH_RC=$?
    rm -f "$CRED"
    CRED=""
    if [ "$PUSH_RC" -eq 0 ]; then
        PUSHED="$BRANCH"
    else
        PUSH_ERR=$(printf '%s' "$PUSH_OUT" | tr '\n' ' ' | cut -c1-180)
        echo "bank: push to ${FORK} failed: ${PUSH_ERR:-no stderr}" >&2
    fi
fi

emit "$PUSHED" "$COMMITS" "$PUSH_ERR"
