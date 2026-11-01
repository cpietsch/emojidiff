"""Blind grading sheets: images from several generators, shuffled together, labelled only by concept and a
neutral code. The key (code -> generator, file) is written separately.

    python blind_sheets.py <out dir> <set: novel|creative|seen> <name=gen_dir> ... [--per 48] [--seed 0]
"""
import json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=") for a in sys.argv[1:] if a.startswith("--"))
out, which = Path(args[0]), args[1]
PER, SEED = int(opts.get("per", 48)), int(opts.get("seed", 0))
prompts = {json.loads(l)["id"]: json.loads(l) for l in open(Path(__file__).parent / "prompts.jsonl")}
items = []
for spec in args[2:]:
    name, d = spec.split("=", 1)
    for f in sorted(Path(d).glob("*.png")):
        pid = f.stem.rsplit("-s", 1)[0]
        if pid in prompts and prompts[pid]["set"] == which:
            items.append({"gen": name, "file": str(f), "concept": prompts[pid]["concept"], "pid": pid})
random.Random(SEED).shuffle(items)
for i, it in enumerate(items):
    it["code"] = f"#{i:03d}"
out.mkdir(parents=True, exist_ok=True)
(out / f"key-{which}.json").write_text(json.dumps(items, indent=0))
C, COLS, LAB = 200, 6, 30
for s in range(0, len(items), PER):
    chunk = items[s:s + PER]
    rows = (len(chunk) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * C, rows * (C + LAB)), "white")
    dr = ImageDraw.Draw(sheet)
    for k, it in enumerate(chunk):
        x, y = (k % COLS) * C, (k // COLS) * (C + LAB)
        sheet.paste(Image.open(it["file"]).convert("RGB").resize((C, C), Image.LANCZOS), (x, y + LAB))
        dr.text((x + 4, y + 2), f"{it['code']} {it['concept'][:30]}", fill="black")
        dr.rectangle([x, y, x + C - 1, y + C + LAB - 1], outline=(190, 190, 190))
    sheet.save(out / f"sheet-{which}-{s // PER:02d}.png")
print(len(items), "images,", (len(items) + PER - 1) // PER, "sheets")
