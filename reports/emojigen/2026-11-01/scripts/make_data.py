"""OpenMoji train split rendered at 1024 px on white, with two captions per icon (short, with tags).

    python make_data.py <out dir>
"""
import io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cairosvg
import pandas as pd
from PIL import Image

OUT = Path(sys.argv[1]); (OUT / "images").mkdir(parents=True, exist_ok=True)
ROOT = Path("data/raw/openmoji/17.0.0")
PREFIX = "openmoji style emoji: "

def render(row):
    hexcode, path = row
    png = cairosvg.svg2png(url=str(ROOT / path), output_width=1024, output_height=1024)
    im = Image.open(io.BytesIO(png)).convert("RGBA")
    bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im)
    bg.convert("RGB").save(OUT / "images" / f"{hexcode}.png", optimize=True)
    return hexcode

def tags(r):
    seen = []
    for t in (r.tags or "").split(",") + (r.openmoji_tags or "").split(","):
        t = t.strip()
        if t and t not in seen and t.lower() not in r.annotation.lower():
            seen.append(t)
    return seen[:6]

d = pd.read_parquet("data/manifests/openmoji-17.0.0-curation-v4-reviewed-primary.parquet")
rows = []
for split in ("primary/train", "primary/validation"):
    for _, r in d[d.split == split].iterrows():
        t = tags(r)
        rows.append({"hexcode": r.hexcode, "split": split.split("/")[1], "annotation": r.annotation,
                     "group": r.group, "caption_short": PREFIX + r.annotation,
                     "caption_tags": PREFIX + r.annotation + (", " + ", ".join(t) if t else ""),
                     "path": r.source_path})
train = [r for r in rows if r["split"] == "train"]
with ProcessPoolExecutor(16) as ex:
    n = sum(1 for _ in ex.map(render, [(r["hexcode"], r["path"]) for r in train], chunksize=16))
(OUT / "captions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print("rendered", n, "train; captions for", len(rows))
