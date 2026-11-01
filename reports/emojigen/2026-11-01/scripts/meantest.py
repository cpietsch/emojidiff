import json, sys, glob, random, torch, numpy as np
from pathlib import Path
from diffusers import AutoencoderKL, StableDiffusionXLPipeline
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from PIL import Image, ImageDraw
C, ck, out = sys.argv[1], sys.argv[2], sys.argv[3]
bf = torch.bfloat16
vae = AutoencoderKL.from_pretrained(f"{C}/vae", torch_dtype=bf)
pipe = StableDiffusionXLPipeline.from_pretrained(f"{C}/sdxl", vae=vae, torch_dtype=bf, variant="fp16")
pipe.unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **json.load(open(Path(ck).parent / "lora_config.json"))))
set_peft_model_state_dict(pipe.unet, load_file(ck)); pipe.to("cuda"); pipe.set_progress_bar_config(disable=True)
files = sorted(glob.glob(f"{C}/data/images/*.png")); random.Random(0).shuffle(files)
with torch.no_grad():
    ms = []
    for f in files[:64]:
        x = torch.from_numpy(np.asarray(Image.open(f).convert("RGB"))).permute(2, 0, 1)[None].cuda().to(bf) / 127.5 - 1
        ms.append((pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor).float().mean((0, 2, 3)))
    mean = torch.stack(ms).mean(0)
print("dataset latent mean", mean.tolist())
torch.save(mean.cpu(), Path(out).with_suffix(".mean.pt"))
prompts = ["openmoji style emoji: grinning face", "openmoji style emoji: moose", "openmoji style emoji: a vampire drinking coffee", "openmoji style emoji: dodo"]
W = 256; sheet = Image.new("RGB", (W * len(prompts), W * 2), "white"); d = ImageDraw.Draw(sheet)
sig = pipe.scheduler.init_noise_sigma
for j, p in enumerate(prompts):
    for i, shift in enumerate((False, True)):
        g = torch.Generator("cuda").manual_seed(1000)
        lat = torch.randn((1, 4, 128, 128), generator=g, device="cuda", dtype=torch.float32)
        if shift:
            lat = lat + (mean.cuda() / sig)[None, :, None, None]
        im = pipe(p, guidance_scale=6.0, num_inference_steps=30, latents=lat.to(bf)).images[0]
        sheet.paste(im.resize((W, W)), (j * W, i * W)); d.text((j * W + 3, i * W + 3), f"shift={shift}", fill="red")
sheet.save(out)
