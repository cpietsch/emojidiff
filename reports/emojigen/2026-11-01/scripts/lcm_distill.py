"""Latent consistency distillation (LCM-LoRA) of a fine-tuned SDXL: a few-step OpenMoji generator.

Teacher: SDXL with the style weights (a LoRA fused into the UNet, or a full fine-tuned UNet), frozen, with
classifier-free guidance w ~ U[w_min, w_max] and a DDIM step over k = 20 of the 1,000 training timesteps.
Student: the same UNet plus a new LoRA; its consistency function c_skip(t) x_t + c_out(t) x0_hat(x_t) must
match, at t_prev, the student's own output (no gradient) on the teacher's DDIM step. Huber loss (c = 0.001).
This follows the LCM-LoRA recipe (Luo et al. 2023) and diffusers' train_lcm_distill_lora_sdxl.py, written
compactly with precomputed latents and text embeddings as in train_sdxl.py.

    python lcm_distill.py --base DIR --vae DIR --data DIR --out DIR --style FILE --style-mode lora|full
        [--rank 64] [--lr 1e-4] [--steps 4000] [--batch 16] [--noise-offset 0.0]
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

p = argparse.ArgumentParser()
for a in ("--base", "--vae", "--data", "--out", "--style"):
    p.add_argument(a, required=True)
p.add_argument("--style-mode", choices=["lora", "full"], required=True)
p.add_argument("--rank", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--res", type=int, default=1024)
p.add_argument("--w-min", type=float, default=3.0)
p.add_argument("--w-max", type=float, default=15.0)
p.add_argument("--ddim-steps", type=int, default=50)
p.add_argument("--huber-c", type=float, default=0.001)
p.add_argument("--noise-offset", type=float, default=0.0)
p.add_argument("--save-every", type=int, default=1000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max-seconds", type=float, default=1e9)
p.add_argument("--variant", default="fp16")
p.add_argument("--limit", type=int, default=0)
args = p.parse_args()

t_start = time.time()
torch.manual_seed(args.seed)
dev = torch.device("cuda")
bf16 = torch.bfloat16
variant = args.variant or None
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "args.json").write_text(json.dumps(vars(args), indent=1))

# ---- data (as train_sdxl.py) ----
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
            ims.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
        x = torch.stack(ims).to(dev, bf16) / 127.5 - 1
        latents.append(vae.encode(x).latent_dist.sample() * vae.config.scaling_factor)
latents = torch.cat(latents).to(bf16)
del vae
tok1 = CLIPTokenizer.from_pretrained(args.base, subfolder="tokenizer")
tok2 = CLIPTokenizer.from_pretrained(args.base, subfolder="tokenizer_2")
te1 = CLIPTextModel.from_pretrained(args.base, subfolder="text_encoder", variant=variant, torch_dtype=bf16).to(dev)
te2 = CLIPTextModelWithProjection.from_pretrained(args.base, subfolder="text_encoder_2", variant=variant,
                                                  torch_dtype=bf16).to(dev)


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
    e, pl = zip(*[encode([r[key] for r in rows[i : i + 64]]) for i in range(0, n, 64)])
    embeds.append(torch.cat(e))
    pooleds.append(torch.cat(pl))
embeds, pooleds = torch.stack(embeds), torch.stack(pooleds)
del te1, te2
torch.cuda.empty_cache()
print(f"prepared {n} icons in {time.time() - t_start:.0f}s", flush=True)

# ---- teacher weights fused into the UNet, then the student LoRA on top ----
unet = UNet2DConditionModel.from_pretrained(args.base, subfolder="unet", variant=variant, torch_dtype=bf16).to(dev)
if args.style_mode == "full":
    unet.load_state_dict(load_file(args.style), strict=True)
else:
    cfg = json.loads((Path(args.style).parent / "lora_config.json").read_text())
    unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **cfg), adapter_name="style")
    res = set_peft_model_state_dict(unet, load_file(args.style), adapter_name="style")
    assert not res.unexpected_keys
    unet.fuse_lora(adapter_names=["style"], lora_scale=1.0)
    unet.unload_lora()
unet.requires_grad_(False)
lcm_cfg = {"r": args.rank, "lora_alpha": args.rank,
           "target_modules": ["to_q", "to_k", "to_v", "to_out.0", "proj_in", "proj_out", "ff.net.0.proj", "ff.net.2",
                              "conv1", "conv2", "conv_shortcut", "downsamplers.0.conv", "upsamplers.0.conv",
                              "time_emb_proj"]}
unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **lcm_cfg), adapter_name="lcm")
for prm in unet.parameters():
    if prm.requires_grad:
        prm.data = prm.data.float()
(out / "lora_config.json").write_text(json.dumps(lcm_cfg))
params = [prm for prm in unet.parameters() if prm.requires_grad]
print(f"student LoRA parameters: {sum(x.numel() for x in params) / 1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2, fused=True)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))

ns = DDPMScheduler.from_pretrained(args.base, subfolder="scheduler")
abar = ns.alphas_cumprod.to(dev)
T = ns.config.num_train_timesteps
k = T // args.ddim_steps
solver_t = torch.arange(1, args.ddim_steps + 1, device=dev) * k - 1  # 19, 39, ..., 999
time_ids = torch.tensor([args.res, args.res, 0, 0, args.res, args.res], device=dev, dtype=bf16)


def boundary(t):
    s = 10.0 * t.float()
    return 0.25 / (s**2 + 0.25), s / (s**2 + 0.25) ** 0.5


def x0_from_eps(x, eps, t):
    a = abar[t].view(-1, 1, 1, 1)
    return (x - (1 - a).sqrt() * eps) / a.sqrt()


def call(x, t, enc, pooled):
    b = x.shape[0]
    with torch.autocast("cuda", dtype=bf16):
        return unet(x.to(bf16), t, encoder_hidden_states=enc,
                    added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids.expand(b, 6)}).sample.float()


def save(tag):
    sd = {kk: v.to(bf16).contiguous() for kk, v in get_peft_model_state_dict(unet, adapter_name="lcm").items()}
    save_file(sd, str(out / f"lcm-{tag}.safetensors"))


log = open(out / "metrics.jsonl", "a")
ema, t_loop = None, time.time()
for step in range(1, args.steps + 1):
    b = args.batch
    idx = torch.randint(0, n, (b,), device=dev)
    which = torch.randint(0, 2, (b,), device=dev)
    enc, pooled = embeds[which, idx], pooleds[which, idx]
    x0 = latents[idx].float()
    noise = torch.randn_like(x0)
    if args.noise_offset:
        noise = noise + args.noise_offset * torch.randn(b, x0.shape[1], 1, 1, device=dev)
    ni = torch.randint(0, args.ddim_steps, (b,), device=dev)
    t = solver_t[ni]
    t_prev = (t - k).clamp(min=0)
    xt = ns.add_noise(x0, noise, t)
    w = (args.w_max - args.w_min) * torch.rand(b, device=dev) + args.w_min

    cs, co = boundary(t)
    unet.enable_adapters()
    eps_s = call(xt, t, enc, pooled)
    pred = cs.view(-1, 1, 1, 1) * xt + co.view(-1, 1, 1, 1) * x0_from_eps(xt, eps_s, t)

    with torch.no_grad():
        unet.disable_adapters()
        eps_c = call(xt, t, enc, pooled)
        eps_u = call(xt, t, torch.zeros_like(enc), torch.zeros_like(pooled))
        eps_g = eps_c + w.view(-1, 1, 1, 1) * (eps_c - eps_u)
        x0_g = x0_from_eps(xt, eps_g, t)
        ap = abar[t_prev].view(-1, 1, 1, 1)
        x_prev = ap.sqrt() * x0_g + (1 - ap).sqrt() * eps_g
        unet.enable_adapters()
        eps_t = call(x_prev, t_prev, enc, pooled)
        cs2, co2 = boundary(t_prev)
        target = cs2.view(-1, 1, 1, 1) * x_prev + co2.view(-1, 1, 1, 1) * x0_from_eps(x_prev, eps_t, t_prev)

    loss = (torch.sqrt((pred - target) ** 2 + args.huber_c**2) - args.huber_c).mean()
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
        rec = {"step": step, "loss": round(lv, 6), "loss_ema": round(ema, 6),
               "sec_per_step": round((time.time() - t_loop) / step, 3),
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % 250 == 0 or step == 1:
            print(json.dumps(rec), flush=True)
    stop = time.time() - t_start > args.max_seconds
    if step % args.save_every == 0 or step == args.steps or stop:
        save(f"{step:05d}")
    if stop:
        break
(out / "summary.json").write_text(json.dumps({"steps_done": step, "train_seconds": round(time.time() - t_loop, 1),
                                              "final_loss_ema": ema}, indent=1))
print("done", step, flush=True)
