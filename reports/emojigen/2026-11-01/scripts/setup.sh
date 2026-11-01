# Piped over one ssh to the Curiosity login node: inputs from the transfer repo, SDXL weights at a fixed
# revision, the environment, an import check, then the arms listed in in/arms.txt (one sbatch per line:
# name|TRAIN_ARGS|GEN_STEPS|GEN_ARGS). Prints one job id per line. The token is read from
# ~/.config/mojidiff/hf_token.
set -euo pipefail
T=$HOME/eai-team11/mojidiff
B=$T/emojigen
UV=/cm/shared/apps/py-uv/0.11.31/bin/uv
HF_TOKEN=$(cat "$HOME/.config/mojidiff/hf_token")
export HF_TOKEN TMPDIR=$T/tmp UV_CACHE_DIR=$T/tmp/uv HF_HOME=$T/hf HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$B" "$T/logs"
HF="$UV tool run --from huggingface_hub>=1.28 hf"
rm -rf "$B/in-dl" && $HF download chrispie/mojidiff-transfer --repo-type dataset --include "emojigen/in/*" \
    --local-dir "$B/in-dl" --quiet >/dev/null
rm -rf "$B/in" && mv "$B/in-dl/emojigen/in" "$B/in"
(cd "$B/in" && sha256sum -c --quiet SHA256SUMS)
if [ ! -f "$B/data/captions.jsonl" ] || ! cmp -s "$B/in/data.sha256" "$B/data.sha256"; then
    rm -rf "$B/data" && mkdir -p "$B/data" && tar -C "$B/data" -xzf "$B/in/data.tar.gz" && cp "$B/in/data.sha256" "$B/data.sha256"
fi
$HF download stabilityai/stable-diffusion-xl-base-1.0 --revision 462165984030d82259a11f4367a4eed129e94a7b \
    --include "*.json" --include "*.txt" --include "*fp16.safetensors" --exclude "vae_1_0/*" \
    --local-dir "$B/sdxl" --quiet >/dev/null
$HF download madebyollin/sdxl-vae-fp16-fix --revision 207b116dae70ace3637169f1ddd2434b91b3a8cd \
    --include config.json --include diffusion_pytorch_model.safetensors --local-dir "$B/vae" --quiet >/dev/null
if [ ! -x "$B/.venv/bin/python" ]; then
    $UV venv -q --python 3.12 "$B/.venv"
    $UV pip install -q --python "$B/.venv/bin/python" torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
    $UV pip install -q --python "$B/.venv/bin/python" diffusers==0.42.1 transformers==5.17.0 peft==0.21.2 \
        safetensors pillow numpy "huggingface_hub>=1.28"
fi
(cd /tmp && "$B/.venv/bin/python" -c "
import torch, diffusers, transformers, peft
from diffusers import StableDiffusionXLPipeline, UNet2DConditionModel
print('torch', torch.__version__, 'diffusers', diffusers.__version__, 'transformers', transformers.__version__, 'import ok')") >&2
du -sh "$B/sdxl" "$B/data" >&2
module load slurm
while IFS='|' read -r name targs gsteps gargs largs; do
    [ -n "$name" ] || continue
    sbatch --parsable --job-name="emojigen-$name" \
        --export=ALL,TRAIN_ARGS="$targs",GEN_STEPS="$gsteps",GEN_ARGS="$gargs",LCM_ARGS="$largs" \
        "$B/in/arm.slurm"
done < "$B/in/arms.txt"
