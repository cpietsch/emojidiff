"""Automatic pre-screen with CLIP ViT-B/32 (not a criterion; used to choose what to grade by eye).

concept top-1: among the concepts of one prompt set, is the image's prompt concept the closest text
("an emoji of <concept>")? style: cosine similarity of the image to its nearest OpenMoji train render.

    python clip_screen.py <name=gen_dir> ...   -> prints one line per generator and set
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

H = Path(__file__).parent
CACHE = Path("/home/dev/.cache/mojidiff/emojigen/clip-train.npy")
dev = "cuda"
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268").to(dev).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", revision="3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268")

@torch.no_grad()
def img_emb(paths):
    out = []
    for i in range(0, len(paths), 64):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + 64]]
        e = model.get_image_features(**proc(images=ims, return_tensors="pt").to(dev))
        e = e if isinstance(e, torch.Tensor) else e.pooler_output
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out).numpy()

@torch.no_grad()
def txt_emb(texts):
    e = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True).to(dev))
    e = e if isinstance(e, torch.Tensor) else e.pooler_output
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()

if CACHE.exists():
    train = np.load(CACHE)
else:
    rows = [json.loads(l) for l in open("/home/dev/.cache/mojidiff/emojigen/data/captions.jsonl")]
    train = img_emb([f"/home/dev/.cache/mojidiff/emojigen/data/images/{r['hexcode']}.png" for r in rows if r["split"] == "train"])
    np.save(CACHE, train)
prompts = [json.loads(l) for l in open(H / "prompts.jsonl")]
res = {}
for spec in sys.argv[1:]:
    name, d = spec.split("=", 1)
    for which in ("novel", "creative", "seen"):
        ps = [p for p in prompts if p["set"] == which]
        T = txt_emb([f"an emoji of {p['concept']}" for p in ps])
        files, truth = [], []
        for k, p in enumerate(ps):
            for f in sorted(Path(d).glob(f"{p['id']}-s*.png")):
                files.append(f); truth.append(k)
        if not files:
            continue
        I = img_emb(files)
        top1 = float(np.mean((I @ T.T).argmax(1) == np.array(truth)))
        style = float(np.mean((I @ train.T).max(1)))
        res[(name, which)] = (top1, style, len(files))
        print(f"{name:24s} {which:8s} n={len(files):3d} concept_top1={top1:.2f} style_nn={style:.3f}", flush=True)
