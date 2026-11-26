#!/bin/bash
# Wait for several Curiosity jobs (one job id per argument) and report when all have finished.
# Always run with bash, never through a zsh loop: zsh does not split "$JOBS" into words.
set -u
W=/tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/wait_job.sh
LIMIT=${LIMIT:-25000}
[ "$#" -gt 0 ] || { echo "usage: wait_jobs.sh <job id>..."; exit 2; }
for j in "$@"; do
    case "$j" in
        *[!0-9]* | '') echo "not a job id: '$j'"; exit 2 ;;
    esac
done
for j in "$@"; do
    bash "$W" "$j" "$LIMIT" > "/tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/wait-$j.out" 2>&1 &
done
wait
echo "all done: $*"
for j in "$@"; do head -2 "/tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad/wait-$j.out"; done
date
