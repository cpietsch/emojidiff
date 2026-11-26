# Current research state

Updated: 2026-11-01 — Curiosity access is lost for good (operator); Emojigen ends at E1-E2, round-1 model is the result

## Where the project stands

The first phase (2026-08-23 to 2026-09-24, Gates A to O) built a render-safe typed SVG codec that
round-trips all 4,006 curated OpenMoji icons, fixed hashed family-disjoint splits (2,681 train / 339
val / 339 test), a paired render evaluation with bootstrap intervals and a run registry. Since
2026-09-27 the model is a small render-to-SVG transcriber (`mojidiff.learning.render2svg`). Full
narrative: `reports/findings.md`; the wrap-up entry of 2026-10-31 summarises the end state.

**Final model:** `r2s-cur-d02-s120k-seed2-53b3108-46294452-47646604` (9.0M parameters, dropout 0.2,
120k steps; best.pt at step 64k), chosen by a declared rule. Untouched test split, float32: greedy
0.0617 [0.0567, 0.0667] against v7 0.0710; best of 8 0.0397. RTX 4080: greedy 388 ms, best of 8
1,022 ms (16 light icons). In Chrome it decodes token for token as Python, WASM 4 threads 1,171 ms per
icon median (`web/`, `reports/browser/m1/`). Checkpoint in `/home/dev/.cache/mojidiff/runs/` and on
the public HF repo `chrispie/mojidiff-checkpoints`.

**What the evidence says** (findings 2026-10-30/31):
- Recipe tuning is closed: dropout 0.2 is the one lever; learning rate, length, depth, width,
  compositions, translation range and Twemoji are level at 2,681 training icons.
- Visually (blind grades, 339 validation icons): greedy 52% recognisable (16% faithful), best of 8 65%
  (22%); vtracer, a classical tracer, 99% (52%) at 1.6 ms on a CPU, and 3x lower pixel error
  (`reports/visual/`). As an image-to-SVG converter the model is not competitive with a tracer; it
  draws familiar templates and drops unfamiliar parts.
- Doodle to emoji (a job a tracer cannot do) failed its declared criterion and fragments real doodles
  (`reports/doodle/2026-10-31-wave-d1/`). The canvas latent and flow prior stopped by their own rules;
  their variations work only for busts, faces, couples and stick figures.

## Last completed action and verification

2026-10-31 21:00: OmniLottie zero-shot probe (Curiosity job 14197; findings 2026-10-31,
`reports/omnilottie/2026-10-31-zero-shot/`): image plus prompt 15/30 recognisable, none faithful, almost no motion,
64.5 s per icon on a B300. No fine-tuning arm.

2026-10-31 17:30: wrap-up. The five browser-milestone agent worktrees were removed with the operator's
approval (their data symlinks unlinked first; main's 67,977 data files unchanged; branches kept); their
Node packages now live in `web/node_modules` (ignored by git; `e2e/modules.mjs` resolves them there).
The recurring check-in loop was cancelled.

## Active jobs

None. On 2026-11-01 the operator confirmed Curiosity access is lost for good; E3 will not run there. The
record of the Emojigen waves follows.


**Emojigen wave E1 (Curiosity, submitted 2026-10-31 ~23:10; operator goal: "10 hours to train a really cool
model on the cluster").** Text-to-OpenMoji: SDXL base 1.0 fine-tuned on the 3,184 primary/train icons (1024 px
renders, captions "openmoji style emoji: <annotation>[, tags]"), vtracer for SVG. Seven arms on one B300 each
(LoRA r32/r128/r64-8k, r32 lr 3e-4, r32 seed 1, full UNet lr 1e-5 and 3e-6) plus prompted base SDXL as the
baseline ("..., flat vector emoji icon, thick black outlines, flat colors, white background"). Scripts and
prompts: `reports/emojigen/2026-11-01/`; the session scratchpad (downloaded job results, sheets, smoke tests,
14 GB) is archived at `/home/dev/.cache/mojidiff/sessions/a6ca9384-scratchpad-2026-11-01/`.
Criteria, declared before results: 80 prompts x 2 seeds (48 validation concepts absent from train, 24 creative,
8 seen). Each image graded blind: (a) a viewer would name the concept, (b) OpenMoji style (flat fills, thick black
outlines, OpenMoji palette, white ground). Success: best arm's (a and b) rate on the 48 novel concepts >= 60% and
>= 20 points above the baseline. Selection: best novel (a and b), ties by creative. Secondary: still recognisable
after vtracer; seconds per image on the RTX 4080. If no arm beats the baseline by 20 points: report and stop.
E1 result (00:00): every arm draws OpenMoji line work but on lavender/grey grounds with shifted colours (seen
"grinning face" pink). Cause: SDXL's terminal SNR is non-zero, so the noisiest training inputs leak the large
latent mean of white-ground icons (per channel +1.42, +0.15, +1.05, -0.71); shifting the initial noise by that mean
turns grounds white (confirmed on the 4080). **Wave E2 (00:03-01:10, done)**: the same recipe with offset noise
0.1 / 0.2 / 0.35 (LoRA r32), r32 seed 1, r64 lr 2e-4, full UNet lr 1e-5 and 5e-6 (offset 0.2). Same criteria.
E2 result: offset 0.35 fixes grounds; blind round 1 (LoRA r32 off 0.35, 2k): both 52% vs baseline 0% (findings
2026-11-01). **Wave E3 not submitted**: the Curiosity ssh gateway answered "server unreachable" from 01:05 to at least 06:35
(22 probes); access was then lost for good. E3's arms stay in `reports/emojigen/2026-11-01/scripts/` and the transfer
repo `emojigen/in/` for any other GPU host. The demo server (`web/emojigen/server.py`,
port 8792, round-1 LoRA in `/home/dev/.cache/mojidiff/emojigen/models/off35-2k/`) was left running on the 4080.

## Artifact durability

- Checkpoints: the final model, vt-v3-d02-s5 and lfp-v2x on `chrispie/mojidiff-checkpoints` (index
  `reports/checkpoints-hf.json`); every Curiosity run in the private dataset `chrispie/mojidiff-transfer`
  (`results/<job>/`), the doodle fine-tunes' best.pt also under `/home/dev/.cache/mojidiff/runs/`.
  The 17 runs held only on gpubox-4080 (v9/v10 arms, RL and doodle smokes; best.pt and latest.pt, 3.0 GB) are
  in the transfer dataset under `local-runs/<run_id>/` (2026-11-26, SHA-256 verified), so losing
  `/home/dev/.cache` costs only rebuildable caches and raw working material.
  Cluster storage is purged after the hackathon; nothing there is needed.
- Visual reviews, tracer and doodle evaluations: `reports/visual/`, `reports/doodle/`; raw sheets,
  degraded sets and traces under `/home/dev/.cache/mojidiff/{visual-review-2026-10-31,doodle-eval,quickdraw}/`;
  vtracer in its own venv at `/home/dev/.cache/mojidiff/tools/vtracer-venv`.
- Speed-up and ensemble work: `/home/dev/.cache/mojidiff/{speedup,ensemble}-2026-10-30/`.
- Code on GitHub `cpietsch/emojidiff` (pushed 2026-10-31 21:10).

## Open items for the operator

- Rotate the Hugging Face token now: a copy stays at `~/.config/mojidiff/hf_token` on Curiosity, which we can no
  longer reach to delete (also at `~/.cache/huggingface/token` here).
- Unanswered demo questions: go/no-go latency thresholds, best of 8 on WebGPU only, ONNX hosting,
  test-icon labels.

## Next smallest evidence-producing action, if the project resumes

The model only beats a tracer if it can draw shapes it has not memorised. Options with evidence behind
them: best of 8 in the browser (the one visible model-side gain, 52% to 65% recognisable); a variations
page for the dense families; or a different training signal (synthetic random-program pretraining was
proposed, never run). Recipe arms on the transcriber are not worth more compute. All ideas collected at the wrap-up (installation concepts,
large-compute uses, model-side bets, what is ruled out): `reports/ideas-2026-10-31.md`.
