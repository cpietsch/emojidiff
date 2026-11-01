#!/bin/bash
#SBATCH --partition=hackathon
#SBATCH --account=eai-hackathon
#SBATCH --qos=eai-team11
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=07:00:00
#SBATCH --output=/home/eai-jdkxz/eai-team11/mojidiff/logs/%x-%j.out
# One emojigen arm: train (TRAIN_ARGS; empty for the base-model baseline), then generate the evaluation
# prompts for each checkpoint step in GEN_STEPS, then upload everything but full-UNet weights to
# results/<job id>/ in the transfer repo, finished by DONE.
set -uo pipefail
B=$HOME/eai-team11/mojidiff/emojigen
OUT=$HOME/eai-team11/mojidiff/results/$SLURM_JOB_ID
PY=$B/.venv/bin/python
mkdir -p "$OUT"
export HF_HOME=$HOME/eai-team11/mojidiff/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false \
       OMP_NUM_THREADS=8 HF_HUB_DISABLE_PROGRESS_BARS=1
echo "$SLURM_JOB_NAME | TRAIN_ARGS=${TRAIN_ARGS:-} | LCM_ARGS=${LCM_ARGS:-} | GEN_STEPS=${GEN_STEPS:-} | GEN_ARGS=${GEN_ARGS:-}" > "$OUT/arm.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$OUT/arm.txt"
G="$PY $B/in/gen.py --base $B/sdxl --vae $B/vae --prompts $B/in/prompts.jsonl ${GEN_ARGS:-}"
if [ -n "${TRAIN_ARGS:-}" ]; then
    $PY "$B/in/train_sdxl.py" --base "$B/sdxl" --vae "$B/vae" --data "$B/data" --out "$OUT/run" --max-seconds "${MAX_SECONDS:-16200}" $TRAIN_ARGS \
        > "$OUT/train.log" 2>&1
    echo "train exit $?" >> "$OUT/exits.txt"
    MODE=$(grep -o -- '--mode [a-z]*' <<< "$TRAIN_ARGS" | cut -d' ' -f2)
    for s in ${GEN_STEPS:-}; do
        ck=$(printf "%s/run/%s-%05d.safetensors" "$OUT" "$MODE" "$s")
        [ -f "$ck" ] || { echo "missing $ck" >> "$OUT/exits.txt"; continue; }
        $G --mode "$MODE" --ckpt "$ck" --out "$OUT/gen-$s" > "$OUT/gen-$s.log" 2>&1
        echo "gen $s exit $?" >> "$OUT/exits.txt"
    done
elif [ -n "${LCM_ARGS:-}" ]; then
    $PY "$B/in/lcm_distill.py" --base "$B/sdxl" --vae "$B/vae" --data "$B/data" --out "$OUT/run" \
        --max-seconds "${MAX_SECONDS:-16200}" $LCM_ARGS > "$OUT/train.log" 2>&1
    echo "distill exit $?" >> "$OUT/exits.txt"
    style=$(grep -o -- '--style [^ ]*' <<< "$LCM_ARGS" | cut -d' ' -f2)
    smode=$(grep -o -- '--style-mode [a-z]*' <<< "$LCM_ARGS" | cut -d' ' -f2)
    for s in ${GEN_STEPS:-}; do
        ck=$(printf "%s/run/lcm-%05d.safetensors" "$OUT" "$s")
        [ -f "$ck" ] || { echo "missing $ck" >> "$OUT/exits.txt"; continue; }
        for k in ${LCM_SAMPLE_STEPS:-4 8}; do
            $PY "$B/in/gen_lcm.py" --base "$B/sdxl" --vae "$B/vae" --prompts "$B/in/prompts.jsonl" --style "$style" \
                --style-mode "$smode" --lcm "$ck" --steps "$k" --out "$OUT/gen-$s-k$k" > "$OUT/gen-$s-k$k.log" 2>&1
            echo "gen $s k$k exit $?" >> "$OUT/exits.txt"
        done
    done
else
    $G --mode none --prompts "$B/in/prompts-base.jsonl" --out "$OUT/gen-base" > "$OUT/gen-base.log" 2>&1
    echo "gen base exit $?" >> "$OUT/exits.txt"
fi
date -u +%FT%TZ > "$OUT/DONE"
for attempt in 1 2 3; do
    HF_HUB_OFFLINE=0 HF_TOKEN=$(cat "$HOME/.config/mojidiff/hf_token") $PY -c "
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id='chrispie/mojidiff-transfer', repo_type='dataset', folder_path=sys.argv[1],
    path_in_repo='results/' + sys.argv[2], ignore_patterns=['run/full-*.safetensors'],
    commit_message='emojigen ' + sys.argv[2])" "$OUT" "$SLURM_JOB_ID" && break
    sleep 60
done
