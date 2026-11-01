"""Few-step generation with a distilled LCM student: style weights fused into the UNet exactly as in
lcm_distill.py, the student LoRA on top, LCMScheduler, guidance 1 (CFG is distilled in).

    python gen_lcm.py --base DIR --vae DIR --prompts FILE --out DIR --style FILE --style-mode lora|full
        --lcm FILE [--steps 4] [--seeds 2] [--res 1024] [--shard 0 --nshards 1]
"""
import argparse, json, time
from pathlib import Path
import torch
from diffusers import AutoencoderKL, LCMScheduler, StableDiffusionXLPipeline
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file

p = argparse.ArgumentParser()
for a in ("--base", "--vae", "--prompts", "--out", "--style", "--lcm"):
    p.add_argument(a, required=True)
p.add_argument("--style-mode", choices=["lora", "full"], required=True)
p.add_argument("--steps", type=int, default=4)
p.add_argument("--seeds", type=int, default=2)
p.add_argument("--res", type=int, default=1024)
p.add_argument("--shard", type=int, default=0)
p.add_argument("--nshards", type=int, default=1)
p.add_argument("--variant", default="fp16")
args = p.parse_args()
bf = torch.bfloat16
dev = torch.device("cuda")
vae = AutoencoderKL.from_pretrained(args.vae, torch_dtype=bf)
pipe = StableDiffusionXLPipeline.from_pretrained(args.base, vae=vae, torch_dtype=bf, variant=args.variant or None)
unet = pipe.unet
if args.style_mode == "full":
    unet.load_state_dict(load_file(args.style), strict=True)
else:
    cfg = json.loads((Path(args.style).parent / "lora_config.json").read_text())
    unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **cfg), adapter_name="style")
    assert not set_peft_model_state_dict(unet, load_file(args.style), adapter_name="style").unexpected_keys
    unet.fuse_lora(adapter_names=["style"], lora_scale=1.0)
    unet.unload_lora()
lcfg = json.loads((Path(args.lcm).parent / "lora_config.json").read_text())
unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **lcfg), adapter_name="lcm")
assert not set_peft_model_state_dict(unet, load_file(args.lcm), adapter_name="lcm").unexpected_keys
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(dev)
pipe.set_progress_bar_config(disable=True)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
rows = [json.loads(line) for line in open(args.prompts)][args.shard :: args.nshards]
timing = open(out / f"timing-{args.shard}.jsonl", "a")
pipe("warmup", num_inference_steps=args.steps, guidance_scale=1.0, height=args.res, width=args.res)
for r in rows:
    for s in range(args.seeds):
        name = f"{r['id']}-s{s}"
        g = torch.Generator(device=dev).manual_seed(1000 + s)
        torch.cuda.synchronize(); t0 = time.time()
        im = pipe(r["prompt"], num_inference_steps=args.steps, guidance_scale=1.0, height=args.res, width=args.res,
                  generator=g).images[0]
        torch.cuda.synchronize()
        timing.write(json.dumps({"name": name, "seconds": round(time.time() - t0, 3)}) + "\n"); timing.flush()
        im.save(out / f"{name}.png")
print("done", len(rows), flush=True)
