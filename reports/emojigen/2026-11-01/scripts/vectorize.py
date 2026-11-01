"""Generated PNG -> SVG with vtracer (the compact settings of the 2026-10-31 tracer baseline), at 512 px,
plus a 256 px render of each SVG for sheets. Prints seconds per icon and mean SVG bytes.

    python vectorize.py <png dir> <out dir>
"""
import io, sys, time
from pathlib import Path
import cairosvg, vtracer
from PIL import Image

src, out = Path(sys.argv[1]), Path(sys.argv[2])
(out / "svg").mkdir(parents=True, exist_ok=True); (out / "png").mkdir(exist_ok=True)
KW = dict(colormode="color", filter_speckle=8, color_precision=4, layer_difference=32, corner_threshold=60,
          length_threshold=6.0, splice_threshold=45, path_precision=2)
secs, sizes = [], []
for f in sorted(src.glob("*.png")):
    tmp = out / "png" / f"{f.stem}-512.png"
    Image.open(f).convert("RGB").resize((512, 512), Image.LANCZOS).save(tmp)
    t0 = time.time()
    vtracer.convert_image_to_svg_py(str(tmp), str(out / "svg" / f"{f.stem}.svg"), **KW)
    secs.append(time.time() - t0)
    svg = (out / "svg" / f"{f.stem}.svg").read_bytes(); sizes.append(len(svg))
    png = cairosvg.svg2png(bytestring=svg, output_width=256, output_height=256, background_color="white")
    Image.open(io.BytesIO(png)).convert("RGB").save(out / "png" / f"{f.stem}.png")
    tmp.unlink()
print(f"{len(secs)} icons, median {sorted(secs)[len(secs)//2]*1000:.0f} ms per icon, mean {sum(sizes)/len(sizes)/1000:.1f} kB SVG")
