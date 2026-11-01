"""Generate images for a prompt list with base SDXL, a LoRA, or a fully fine-tuned UNet.

    python gen.py --base DIR --vae DIR --prompts prompts.jsonl --out DIR [--ckpt FILE --mode lora|full]
        [--seeds 2] [--steps 30] [--cfg 6.0] [--res 1024] [--suffix TEXT] [--shard 0 --nshards 1]

prompts.jsonl rows: {"id", "prompt"}. Writes <id>-s<seed>.png and timing.jsonl (seconds per image,
all denoising steps and the VAE decode, batch 1).
"""

import argparse
import json
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKL, StableDiffusionXLPipeline
from safetensors.torch import load_file

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--vae", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--out", required=True)
p.add_argument("--ckpt", default=None)
p.add_argument("--mode", choices=["lora", "full", "none"], default="none")
p.add_argument("--seeds", type=int, default=2)
p.add_argument("--steps", type=int, default=30)
p.add_argument("--cfg", type=float, default=6.0)
p.add_argument("--res", type=int, default=1024)
p.add_argument("--suffix", default="")
p.add_argument("--shard", type=int, default=0)
p.add_argument("--nshards", type=int, default=1)
p.add_argument("--variant", default="fp16")
args = p.parse_args()

bf16 = torch.bfloat16
dev = torch.device("cuda")
vae = AutoencoderKL.from_pretrained(args.vae, torch_dtype=bf16)
pipe = StableDiffusionXLPipeline.from_pretrained(args.base, vae=vae, torch_dtype=bf16, variant=args.variant or None)
if args.mode == "lora":
    from peft import LoraConfig
    from peft.utils import set_peft_model_state_dict

    cfg = json.loads((Path(args.ckpt).parent / "lora_config.json").read_text())
    pipe.unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **cfg))
    res = set_peft_model_state_dict(pipe.unet, load_file(args.ckpt))
    assert not res.unexpected_keys, res.unexpected_keys[:5]
elif args.mode == "full":
    missing, unexpected = pipe.unet.load_state_dict(load_file(args.ckpt), strict=True), None
pipe = pipe.to(dev)
pipe.set_progress_bar_config(disable=True)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(line) for line in open(args.prompts)]
rows = rows[args.shard :: args.nshards]
timing = open(out / f"timing-{args.shard}.jsonl", "a")
for r in rows:
    for s in range(args.seeds):
        name = f"{r['id']}-s{s}"
        if (out / f"{name}.png").exists():
            continue
        g = torch.Generator(device=dev).manual_seed(1000 + s)
        torch.cuda.synchronize()
        t0 = time.time()
        im = pipe(r["prompt"] + args.suffix, num_inference_steps=args.steps, guidance_scale=args.cfg,
                  height=args.res, width=args.res, generator=g).images[0]
        torch.cuda.synchronize()
        sec = time.time() - t0
        im.save(out / f"{name}.png")
        timing.write(json.dumps({"name": name, "seconds": round(sec, 3)}) + "\n")
        timing.flush()
print("done", len(rows), "prompts", flush=True)
