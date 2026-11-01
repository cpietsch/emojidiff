import json, sys
from PIL import Image, ImageDraw
S = "/tmp/claude-1000/-home-dev-workspace-mojidiff/a6ca9384-48e0-495c-be83-9d6702e31fd4/scratchpad"
R, out = sys.argv[1], sys.argv[2]
seed = sys.argv[3] if len(sys.argv) > 3 else "0"
ps = [json.loads(l) for l in open(f"{S}/emojigen/prompts.jsonl")]
pick = [p for p in ps if p['set'] == 'novel'][:16:2] + [p for p in ps if p['set'] == 'creative'][:16:2] + [p for p in ps if p['set'] == 'seen']
C = 200; sh = Image.new('RGB', (C * 8, (C + 18) * 3), 'white'); d = ImageDraw.Draw(sh)
for i, p in enumerate(pick):
    x, y = (i % 8) * C, (i // 8) * (C + 18)
    sh.paste(Image.open(f"{R}/{p['id']}-s{seed}.png").resize((C, C)), (x, y + 18)); d.text((x + 3, y + 3), p['concept'][:32], fill='black')
sh.save(out)
