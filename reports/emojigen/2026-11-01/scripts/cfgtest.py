import json, sys, torch
from pathlib import Path
from diffusers import AutoencoderKL, StableDiffusionXLPipeline
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file
from PIL import Image, ImageDraw
C, ck, out = sys.argv[1], sys.argv[2], sys.argv[3]
vae = AutoencoderKL.from_pretrained(f"{C}/vae", torch_dtype=torch.bfloat16)
pipe = StableDiffusionXLPipeline.from_pretrained(f"{C}/sdxl", vae=vae, torch_dtype=torch.bfloat16, variant="fp16")
pipe.unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **json.load(open(Path(ck).parent / "lora_config.json"))))
set_peft_model_state_dict(pipe.unet, load_file(ck)); pipe.to("cuda"); pipe.set_progress_bar_config(disable=True)
prompts = ["openmoji style emoji: grinning face", "openmoji style emoji: moose"]
confs = [(2.0, None), (4.0, None), (7.0, None), (7.0, "checkerboard, gray background, texture, pattern")]
W = 256; sheet = Image.new("RGB", (W * len(confs), W * len(prompts)), "white"); d = ImageDraw.Draw(sheet)
for i, p in enumerate(prompts):
    for j, (cfg, neg) in enumerate(confs):
        im = pipe(p, negative_prompt=neg, guidance_scale=cfg, num_inference_steps=30, generator=torch.Generator("cuda").manual_seed(1000)).images[0]
        sheet.paste(im.resize((W, W)), (j * W, i * W)); d.text((j * W + 3, i * W + 3), f"cfg {cfg} neg {bool(neg)}", fill="red")
sheet.save(out)
