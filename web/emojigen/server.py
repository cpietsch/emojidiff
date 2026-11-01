"""Emojigen demo server: text prompt -> OpenMoji-style image (fine-tuned SDXL) -> SVG (vtracer).

Runs on the RTX 4080. One request at a time; each response carries the measured milliseconds for
generation (all denoising steps and the VAE decode) and for tracing.

    PYTHONPATH=<diffusers site> .venv/bin/python web/emojigen/server.py --style LORA.safetensors
        [--style-mode lora|full] [--lcm STUDENT.safetensors] [--port 8792]

With --lcm the sampler is LCM at 4 steps (guidance distilled in); else Euler, 30 steps, CFG 6.
"""

import argparse
import base64
import io
import json
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import vtracer
from diffusers import AutoencoderKL, LCMScheduler, StableDiffusionXLPipeline
from peft import LoraConfig
from peft.utils import set_peft_model_state_dict
from safetensors.torch import load_file

HERE = Path(__file__).parent
CACHE = Path("/home/dev/.cache/mojidiff/emojigen")
PREFIX = "openmoji style emoji: "
TRACE = dict(
    colormode="color",
    filter_speckle=8,
    color_precision=4,
    layer_difference=32,
    corner_threshold=60,
    length_threshold=6.0,
    splice_threshold=45,
    path_precision=2,
)

p = argparse.ArgumentParser()
p.add_argument("--style", required=True)
p.add_argument("--style-mode", choices=["lora", "full"], default="lora")
p.add_argument("--lcm", default=None)
p.add_argument("--port", type=int, default=8792)
p.add_argument("--host", default="0.0.0.0")
args = p.parse_args()

bf = torch.bfloat16
vae = AutoencoderKL.from_pretrained(CACHE / "vae", torch_dtype=bf)
pipe = StableDiffusionXLPipeline.from_pretrained(
    CACHE / "sdxl", vae=vae, torch_dtype=bf, variant="fp16"
)
unet = pipe.unet
if args.style_mode == "full":
    unet.load_state_dict(load_file(args.style), strict=True)
else:
    cfg = json.loads((Path(args.style).parent / "lora_config.json").read_text())
    unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **cfg), adapter_name="style")
    assert not set_peft_model_state_dict(
        unet, load_file(args.style), adapter_name="style"
    ).unexpected_keys
    unet.fuse_lora(adapter_names=["style"], lora_scale=1.0)
    unet.unload_lora()
if args.lcm:
    lcfg = json.loads((Path(args.lcm).parent / "lora_config.json").read_text())
    unet.add_adapter(LoraConfig(init_lora_weights="gaussian", **lcfg), adapter_name="lcm")
    assert not set_peft_model_state_dict(
        unet, load_file(args.lcm), adapter_name="lcm"
    ).unexpected_keys
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    STEPS, CFG = 4, 1.0
else:
    STEPS, CFG = 30, 6.0
pipe = pipe.to("cuda")
pipe.set_progress_bar_config(disable=True)
lock = threading.Lock()


def generate(prompt: str, seed: int, steps: int) -> dict:
    with lock:
        g = torch.Generator("cuda").manual_seed(seed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        im = pipe(
            PREFIX + prompt, num_inference_steps=steps, guidance_scale=CFG, generator=g
        ).images[0]
        torch.cuda.synchronize()
        gen_ms = (time.perf_counter() - t0) * 1000
    small = im.resize((512, 512))
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.png", Path(d) / "out.svg"
        small.save(src)
        t1 = time.perf_counter()
        vtracer.convert_image_to_svg_py(str(src), str(dst), **TRACE)
        trace_ms = (time.perf_counter() - t1) * 1000
        svg = dst.read_text()
    buf = io.BytesIO()
    small.save(buf, format="PNG")
    return {
        "png": base64.b64encode(buf.getvalue()).decode(),
        "svg": svg,
        "gen_ms": round(gen_ms),
        "trace_ms": round(trace_ms, 1),
        "steps": steps,
        "seed": seed,
        "svg_bytes": len(svg),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/info":
            self._send(
                200,
                json.dumps(
                    {"steps": STEPS, "lcm": bool(args.lcm), "gpu": torch.cuda.get_device_name()}
                ).encode(),
                "application/json",
            )
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/generate":
            self._send(404, b"not found", "text/plain")
            return
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
            prompt = str(req.get("prompt", "")).strip()[:200]
            if not prompt:
                raise ValueError("empty prompt")
            res = generate(prompt, int(req.get("seed", 0)), int(req.get("steps", STEPS)))
            self._send(200, json.dumps(res).encode(), "application/json")
        except (ValueError, json.JSONDecodeError) as e:
            self._send(400, json.dumps({"error": str(e)}).encode(), "application/json")

    def log_message(self, fmt: str, *a: object) -> None:
        print(f"{self.address_string()} {fmt % a}", flush=True)


generate("warm up", 0, STEPS)
print(f"ready on {args.host}:{args.port} ({STEPS} steps, lcm={bool(args.lcm)})", flush=True)
ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
