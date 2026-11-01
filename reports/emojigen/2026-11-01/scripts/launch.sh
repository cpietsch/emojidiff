#!/bin/bash
# Upload inputs, run setup over one ssh (it submits one job per line of arms.txt), then wait for every job.
set -uo pipefail
hf upload chrispie/mojidiff-transfer /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/emojigen/in emojigen/in --repo-type dataset --quiet > /dev/null || { echo "upload failed"; exit 1; }
echo "inputs uploaded $(date +%T)"
timeout 3000 ssh -o ConnectTimeout=20 curiosity "bash -l -s" < /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/emojigen/setup.sh > /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/emojigen/setup.out 2> /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/emojigen/setup.err || echo "ssh exit $?"
mapfile -t JOBS < <(grep -E '^[0-9]{5}$' /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/emojigen/setup.out)
grep -E "import ok|G\s|Error|error" /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/emojigen/setup.err | grep -v hostkeys | tail -6
echo "submitted ${#JOBS[@]}: ${JOBS[*]} $(date +%T)"
[ "${#JOBS[@]}" -gt 0 ] || { grep -v "hostkeys\|Hint\|Still waiting" /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/emojigen/setup.err | tail -15; exit 3; }
echo "${JOBS[*]}" > /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/emojigen/jobs-wave3.txt
LIMIT=30000 bash /tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/wait_jobs.sh "${JOBS[@]}"
