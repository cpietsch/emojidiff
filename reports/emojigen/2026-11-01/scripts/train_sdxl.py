"""Fine-tune SDXL on OpenMoji renders: LoRA on the UNet's attention, or the full UNet.

Latents (VAE, fp16-fix) and both text encoders' embeddings are computed once and kept on the GPU,
so a training step is one UNet forward and backward. Epsilon prediction, uniform timesteps,
min-SNR(5) weighting, 10% caption dropout to zero embeddings (SDXL's empty-prompt convention).
Each icon has two captions (short, with tags); one is drawn per sample. --noise-offset adds a random
per-channel constant to the noise: SDXL's schedule never reaches zero SNR, so without it the noisiest
inputs leak the latent mean of the white-ground icons and sampling from zero-mean noise misses it.

    python train_sdxl.py --base DIR --vae DIR --data DIR --out DIR --mode lora|full [--rank 32]
        [--lr 1e-4] [--steps 4000] [--batch 16] [--res 1024] [--save-every 1000] [--seed 0]
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from PIL import Image
from safetensors.torch import save_file
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

p = argparse.ArgumentParser()
p.add_argument("--base", required=True)
p.add_argument("--vae", required=True)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--mode", choices=["lora", "full"], required=True)
p.add_argument("--rank", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--res", type=int, default=1024)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--save-every", type=int, default=1000)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--snr-gamma", type=float, default=5.0)
p.add_argument("--noise-offset", type=float, default=0.0,
               help="per-sample, per-channel constant added to the noise (offset noise)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max-seconds", type=float, default=1e9)
p.add_argument("--variant", default="fp16")
p.add_argument("--limit", type=int, default=0, help="use only the first N icons (smoke tests)")
args = p.parse_args()

t_start = time.time()
torch.manual_seed(args.seed)
random.seed(args.seed)
np.random.seed(args.seed)
dev = torch.device("cuda")
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "args.json").write_text(json.dumps(vars(args), indent=1))
bf16 = torch.bfloat16
variant = args.variant or None

# ---- data ----
rows = [json.loads(line) for line in open(Path(args.data) / "captions.jsonl")]
rows = [r for r in rows if r["split"] == "train"]
if args.limit:
    rows = rows[: args.limit]
n = len(rows)

vae = AutoencoderKL.from_pretrained(args.vae, torch_dtype=bf16).to(dev).eval()
latents = []
with torch.no_grad():
    for i in range(0, n, 32):
        ims = []
        for r in rows[i : i + 32]:
            im = Image.open(Path(args.data) / "images" / f"{r['hexcode']}.png").convert("RGB")
            if im.size != (args.res, args.res):
                im = im.resize((args.res, args.res), Image.LANCZOS)
            ims.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1))
        x = torch.stack(ims).to(dev, bf16) / 127.5 - 1
        latents.append(vae.encode(x).latent_dist.sample() * vae.config.scaling_factor)
latents = torch.cat(latents).to(bf16)
scaling = vae.config.scaling_factor
del vae
torch.cuda.empty_cache()

tok1 = CLIPTokenizer.from_pretrained(args.base, subfolder="tokenizer")
tok2 = CLIPTokenizer.from_pretrained(args.base, subfolder="tokenizer_2")
te1 = CLIPTextModel.from_pretrained(args.base, subfolder="text_encoder", variant=variant, torch_dtype=bf16).to(dev).eval()
te2 = CLIPTextModelWithProjection.from_pretrained(args.base, subfolder="text_encoder_2", variant=variant,
                                                  torch_dtype=bf16).to(dev).eval()


@torch.no_grad()
def encode(prompts):
    hs, pooled = [], None
    for tok, te in ((tok1, te1), (tok2, te2)):
        ids = tok(prompts, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(dev)
        o = te(ids, output_hidden_states=True)
        hs.append(o.hidden_states[-2])
        if te is te2:
            pooled = o.text_embeds
    return torch.cat(hs, dim=-1), pooled


embeds, pooleds = [], []
for key in ("caption_short", "caption_tags"):
    e, pl = [], []
    for i in range(0, n, 64):
        a, b = encode([r[key] for r in rows[i : i + 64]])
        e.append(a)
        pl.append(b)
    embeds.append(torch.cat(e))
    pooleds.append(torch.cat(pl))
embeds = torch.stack(embeds)  # (2, n, 77, 2048)
pooleds = torch.stack(pooleds)  # (2, n, 1280)
del te1, te2
torch.cuda.empty_cache()
prep_s = time.time() - t_start
print(f"prepared {n} icons in {prep_s:.0f}s: latents {tuple(latents.shape)}", flush=True)

# ---- model ----
unet = UNet2DConditionModel.from_pretrained(args.base, subfolder="unet", variant=variant,
                                            torch_dtype=bf16 if args.mode == "lora" else torch.float32).to(dev)
if args.mode == "lora":
    from peft import LoraConfig
    from peft.utils import get_peft_model_state_dict

    unet.requires_grad_(False)
    lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.rank, init_lora_weights="gaussian",
                          target_modules=["to_k", "to_q", "to_v", "to_out.0"])
    unet.add_adapter(lora_cfg)
    for prm in unet.parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
    (out / "lora_config.json").write_text(json.dumps({"r": args.rank, "lora_alpha": args.rank,
                                                      "target_modules": ["to_k", "to_q", "to_v", "to_out.0"]}))
params = [prm for prm in unet.parameters() if prm.requires_grad]
n_train = sum(prm.numel() for prm in params)
print(f"trainable parameters: {n_train / 1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2, fused=True)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
noise_sched = DDPMScheduler.from_pretrained(args.base, subfolder="scheduler")
alphas = noise_sched.alphas_cumprod.to(dev)
time_ids = torch.tensor([args.res, args.res, 0, 0, args.res, args.res], device=dev, dtype=bf16)


def save(tag):
    if args.mode == "lora":
        sd = {k: v.to(bf16).contiguous() for k, v in get_peft_model_state_dict(unet).items()}
    else:
        sd = {k: v.to(bf16).contiguous() for k, v in unet.state_dict().items()}
    save_file(sd, str(out / f"{args.mode}-{tag}.safetensors"))


unet.train()
log = open(out / "metrics.jsonl", "a")
ema, t_loop = None, time.time()
for step in range(1, args.steps + 1):
    idx = torch.randint(0, n, (args.batch,), device=dev)
    which = torch.randint(0, 2, (args.batch,), device=dev)
    enc = embeds[which, idx]
    pooled = pooleds[which, idx]
    drop = torch.rand(args.batch, device=dev) < args.dropout
    enc = torch.where(drop[:, None, None], torch.zeros_like(enc), enc)
    pooled = torch.where(drop[:, None], torch.zeros_like(pooled), pooled)
    x0 = latents[idx].float()
    noise = torch.randn_like(x0)
    if args.noise_offset:
        noise = noise + args.noise_offset * torch.randn(args.batch, x0.shape[1], 1, 1, device=dev)
    t = torch.randint(0, noise_sched.config.num_train_timesteps, (args.batch,), device=dev)
    xt = noise_sched.add_noise(x0, noise, t)
    with torch.autocast("cuda", dtype=bf16):
        pred = unet(xt.to(bf16), t, encoder_hidden_states=enc,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids.expand(args.batch, 6)}).sample
    mse = F.mse_loss(pred.float(), noise, reduction="none").mean(dim=(1, 2, 3))
    snr = alphas[t] / (1 - alphas[t])
    weight = torch.clamp(snr, max=args.snr_gamma) / snr
    loss = (weight * mse).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    lv = loss.item()
    if not math.isfinite(lv):
        raise SystemExit(f"non-finite loss at step {step}")
    ema = lv if ema is None else 0.98 * ema + 0.02 * lv
    if step % 25 == 0 or step == 1:
        sps = (time.time() - t_loop) / step
        rec = {"step": step, "loss": round(lv, 5), "loss_ema": round(ema, 5), "lr": sched.get_last_lr()[0],
               "sec_per_step": round(sps, 3), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 250 == 0 or step == 1:
            print(json.dumps(rec), flush=True)
    stop = time.time() - t_start > args.max_seconds
    if step % args.save_every == 0 or step == args.steps or stop:
        save(f"{step:05d}")
    if stop:
        print(f"time limit at step {step}", flush=True)
        break
summary = {"steps_done": step, "train_seconds": round(time.time() - t_loop, 1), "prep_seconds": round(prep_s, 1),
           "trainable_params": n_train, "icons": n, "final_loss_ema": ema, "latent_scaling": scaling,
           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
(out / "summary.json").write_text(json.dumps(summary, indent=1))
print("done", json.dumps(summary), flush=True)
