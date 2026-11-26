"""Inference knobs on one style LoRA: LoRA scale x CFG, on the 48 novel prompts, seed 0.

    python knobs.py <cache> <lora> <out dir> scale:cfg ...
"""
import json
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKL, StableDiffusionXLPipeline
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file

C, ck, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
confs = [tuple(float(x) for x in a.split(":")) for a in sys.argv[4:]]
bf = torch.bfloat16
vae = AutoencoderKL.from_pretrained(f"{C}/vae", torch_dtype=bf)
pipe = StableDiffusionXLPipeline.from_pretrained(f"{C}/sdxl", vae=vae, torch_dtype=bf, variant="fp16")
cfg = json.load(open(Path(ck).parent / "lora_config.json"))
pipe.unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **cfg), adapter_name="style")
set_peft_model_state_dict(pipe.unet, load_file(ck), adapter_name="style")
pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)
ps = [json.loads(line) for line in open(Path(__file__).parent / "prompts.jsonl")]
ps = [p for p in ps if p["set"] == "novel"]
for scale, g in confs:
    pipe.unet.set_adapters(["style"], weights=[scale])
    d = out / f"scale{scale}-cfg{g}"
    d.mkdir(parents=True, exist_ok=True)
    for p in ps:
        if (d / f"{p['id']}-s0.png").exists():
            continue
        im = pipe(p["prompt"], guidance_scale=g, num_inference_steps=30,
                  generator=torch.Generator("cuda").manual_seed(1000)).images[0]
        im.save(d / f"{p['id']}-s0.png")
    print("done", d.name, flush=True)
