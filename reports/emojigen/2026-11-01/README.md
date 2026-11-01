# Emojigen: text to OpenMoji-style emoji (2026-10-31/11-01, Curiosity)

Operator goal: "10 hours to train a really cool model on the cluster". The model: SDXL base 1.0 fine-tuned on the
3,184 primary/train OpenMoji icons (1024 px renders on white, captions "openmoji style emoji: <annotation>[, tags]"),
so that any prompt comes out in OpenMoji style; vtracer turns the picture into an SVG. Validation concepts are
held out, so prompting them tests drawing new things in the style, which every earlier MojiDiff model failed.

Scripts: `scripts/` (trainer `train_sdxl.py`: precomputed latents and text embeddings, LoRA or full UNet,
min-SNR(5), 10% caption dropout, `--noise-offset`; generation `gen.py`; LCM distillation `lcm_distill.py` and
`gen_lcm.py`, written and tested on a tiny SDXL, not yet run at scale). Prompts: `prompts.jsonl` (48 validation
concepts absent from train, 24 creative, 8 seen) and `prompts-base.jsonl` (the baseline's style-prompted version).
Generated images, checkpoints and logs: Hugging Face `chrispie/mojidiff-transfer` `results/<job>/`, local copies
under the session scratchpad and `/home/dev/.cache/mojidiff/emojigen/`.

## Waves

| wave | jobs | arms | outcome |
|---|---|---|---|
| E1 | 14217-14224 | LoRA r32/r128/r64-8k, r32 lr 3e-4, r32 seed 1, full UNet lr 1e-5/3e-6, base baseline | OpenMoji line work, but lavender/grey grounds and shifted colours in every arm |
| E2 | 14235-14241 | offset noise 0.1/0.2/0.35 (LoRA r32), r32 seed 1, r64 lr 2e-4, full lr 1e-5/5e-6 (offset 0.2) | white grounds; 0.1-0.2 sparse line art, 0.35 filled OpenMoji-like icons |
| E3 | not submitted | offsets 0.5/0.7/1.0, r64, full, seed 1, LCM distillation from E2's best | Curiosity ssh gateway "server unreachable" from 01:05 |

**The E1 failure and its fix.** SDXL's noise schedule never reaches zero signal (at t = 999 about 7% of the clean
latent remains). White-ground icons encode to latents with large per-channel means (+1.42, +0.15, +1.05, -0.71), so
the noisiest training inputs still carry that mean, and sampling from zero-mean noise cannot find it: grounds come
out lavender and colours shift ("grinning face" pink). Shifting the initial noise by the dataset mean turns grounds
white (`sheets/meantest.jpg`). Offset noise (a random per-channel constant added to the training noise) removes
the cue; it must be large for this data: 0.1-0.2 overshoot into sparse line art, 0.35 gives filled icons
(`sheets/peek-14238.jpg` vs `peek-14237.jpg`).

Training speed on one B300: 0.58 s per step (LoRA, batch 16, 1024 px), 0.64 s (full UNet); peak 125 / 167 GB.

## Grades, round 1 (blind, one grader: Claude)

48 novel concepts x 2 seeds, mixed and shuffled with the baseline, each image graded (a) a viewer would name the
concept, (b) OpenMoji style. `grades-r1/` (key and grades). Not fully blind on style: the baseline's sticker look
is recognisable.

| generator | concept | style | both |
|---|---|---|---|
| LoRA r32, offset 0.35, 2k steps (job 14237) | 54% | 94% | **52%** |
| base SDXL, style-prompted | 67% | 0% | 0% |

Creative prompts (24 x 2, same grading; (a) means the whole prompt is depicted, `grades-r1/*creative*`):
fine-tuned 48% whole prompt, 100% style, **48% both**; baseline 79%, 2%, 0%.

The declared criterion (both >= 60% and >= 20 points above the baseline) is not met yet: +52 points, but 52% < 60%.
Longer training trades concept knowledge for style (CLIP pre-screen, `clip-screen-w1w2.txt`: every arm's 2k
checkpoint names more concepts than its 4k one). Inference knobs on the best LoRA (scale 0.65-1.0, CFG 6-9) do not
help by eye (`clip-screen-knobs.txt`).

## Speed on the RTX 4080 (batch 1, 1024 px, all steps and the VAE decode)

| sampler | seconds per image |
|---|---|
| Euler, 30 steps, CFG 6 (graded setting) | 5.6 |
| generic LCM-LoRA + style LoRA, 4 / 8 steps | 0.81 / 1.38 (visibly worse shapes) |
| vtracer to SVG at 512 px (CPU) | 0.017-0.024, about 18 kB per SVG |

## Demo

`web/emojigen/` (server.py + index.html): prompt -> image -> SVG with measured times, on the 4080:
`PYTHONPATH=/home/dev/.cache/mojidiff/tools/diffusers-site .venv/bin/python web/emojigen/server.py --style
/home/dev/.cache/mojidiff/emojigen/models/off35-2k/lora-02000.safetensors` (port 8792).
