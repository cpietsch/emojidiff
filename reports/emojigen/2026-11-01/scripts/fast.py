"""Style LoRA + LCM-LoRA on SDXL: few-step sampling, timed per image (batch 1, 1024 px, all steps and VAE decode).

    python fast.py <cache dir> <style lora> <out.jpg> [style weight=1.0] [steps list=4,8]
"""
import json, sys, time, torch
from pathlib import Path
from diffusers import AutoencoderKL, StableDiffusionXLPipeline, LCMScheduler
from diffusers.utils import convert_state_dict_to_diffusers
from safetensors.torch import load_file
from PIL import Image, ImageDraw
C, ck, out = sys.argv[1], sys.argv[2], sys.argv[3]
w = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
steps_list = [int(s) for s in (sys.argv[5] if len(sys.argv) > 5 else "4,8").split(",")]
bf = torch.bfloat16
vae = AutoencoderKL.from_pretrained(f"{C}/vae", torch_dtype=bf)
pipe = StableDiffusionXLPipeline.from_pretrained(f"{C}/sdxl", vae=vae, torch_dtype=bf, variant="fp16").to("cuda")
cfg = json.load(open(Path(ck).parent / "lora_config.json"))
sd = convert_state_dict_to_diffusers(load_file(ck))
sd = {f"unet.{k}": v for k, v in sd.items()}
pipe.load_lora_weights(sd, adapter_name="style")
pipe.load_lora_weights(f"{C}/lcm-lora", weight_name="pytorch_lora_weights.safetensors", adapter_name="lcm")
pipe.set_adapters(["style", "lcm"], adapter_weights=[w * cfg["lora_alpha"] / cfg["r"], 1.0])
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
pipe.set_progress_bar_config(disable=True)
prompts = ["openmoji style emoji: moose", "openmoji style emoji: a vampire drinking coffee", "openmoji style emoji: dodo", "openmoji style emoji: grinning face"]
W = 256; sheet = Image.new("RGB", (W * len(prompts), W * len(steps_list)), "white"); d = ImageDraw.Draw(sheet)
pipe("warmup", num_inference_steps=4, guidance_scale=1.0)
for i, st in enumerate(steps_list):
    ts = []
    for j, p in enumerate(prompts):
        torch.cuda.synchronize(); t0 = time.time()
        im = pipe(p, num_inference_steps=st, guidance_scale=1.0, generator=torch.Generator("cuda").manual_seed(1000)).images[0]
        torch.cuda.synchronize(); ts.append(time.time() - t0)
        sheet.paste(im.resize((W, W)), (j * W, i * W)); d.text((j * W + 3, i * W + 3), f"{st} steps", fill="red")
    print(f"{st} steps: {sorted(ts)[len(ts)//2]:.2f} s per image (median of {len(ts)})", flush=True)
sheet.save(out)
