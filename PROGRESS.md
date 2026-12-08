# LvW-Clone: progress

Asked 2026-12-08: a better voice cloner from RE-USE-Lite(-Inworld) + Zyphra ZONOS3-Mini, trained on this Mac (M4, 16 GB),
stored on SDrive, runnable in webia, public on GitHub + HF under Apache-2.0. Afterwards: benchmark every unbenchmarked
model of the user on HF/GitHub. "Do not ask any questions."

## Design
- Cloning = ZONOS3-Mini (Apache-2.0 weights, MIT code) in **speaker-embedding mode** (192-d MECT-B2, `ownmect_s2`).
  Web engine in embedding mode needs only `web/spk` (45 MB) besides backbone + zac; the reference path would pull 2.8 GB.
- The trained part = **LvW-Clone-Cleaner**: RE-USE-Lite-Inworld (2.38M, OpenMDW-1.1 → relicensed Apache-2.0, OpenMDW copy + NVIDIA notices kept)
  fine-tuned on MPS with its old enhancement loss + a speaker loss `1 - cos(MECT(enhanced), MECT(clean))` through the
  frozen ZONOS3 MECT-B2 (differentiable Kaldi fbank). Data: existing re-use-lite VBD crops on SDrive (no relabel).
- Pipeline: noisy reference → cleaner (16 kHz) → MECT embedding → ZONOS3-Mini → 44.1 kHz speech.

## Gate (fixed before training; publish either way, result stated on the card)
Held-out set: ≥20 speakers from LibriTTS-R test-clean (never in training) mixed with noise at 0–10 dB SNR, ~48 clones per condition.
Conditions: raw noisy ref, Lite-Inworld cleaned, LvW-Clone cleaned, clean ref (upper bound), clean ref through LvW-Clone (no-harm).
Scorer: independent speaker verification (microsoft/wavlm-base-plus-sv), never MECT. WER: Whisper.
- G1 SIM(LvW) > SIM(raw noisy) and SIM(LvW) ≥ SIM(Lite-Inworld) (means, paired bootstrap CI reported)
- G2 WER(LvW) ≤ WER(raw noisy) + 1.0 point
- G3 no-harm: SIM(clean→LvW) ≥ 0.98 × SIM(clean)
- G4 runs in webia (Chromium WebGPU)

## Facts (2026-12-08)
- Venvs on the Mac: ~/lvw-clone-tools/.venv (torch 2.15, training/eval) and ~/lvw-clone-tools/zonos-venv (ZONOS3 MLX server, `uv sync --locked --package zonos3-mlx` with UV_PROJECT_ENVIRONMENT; needs the fusealign submodule).
- MECT: VPR.forward does CMN under no_grad → lvw_clone/mect.py does CMN itself; output equals the official forward (1e-6 CPU, 0 MPS).
- The released Inworld cleaner HURTS the MECT embedding: train_val spk loss 0.317 cleaned vs 0.274 raw noisy.
- MPS: forward with grad needs 13 GB (swap, 60+ s/step). Gradient checkpointing per TSMamba block → 6.6 GB, 0.37 s/step enhancer-only; with MECT on MPS 2.35 s/step (CPU MECT 3.05).
- Eval set: evalset/libritts-musan, 48 refs, 24 LibriTTS-R test-clean speakers (shards 0-1), 60 MUSAN noises, SNR 0-10 dB.

## Status
- [x] env, downloads (HF_HOME on SDrive; only gguf backbone/zac-keep2/spk/steer + speaker_encoders)
- [x] torch MECT loads + grads flow through fbank
- [x] smoke train 2 steps + resume; [ ] r1: 3000 steps, batch 2, SPK 0.5, runs/r1, logs/train-r1.log (started 2026-12-08 ~12:25)
- [ ] eval set + end-to-end eval (never at the same time as training)
- [ ] formats: safetensors, GGUF (audio.cpp), MLX; parity vs CPU
- [ ] webia branch from main, PR
- [ ] publish GitHub Gitguy268/lvw-clone + HF Lucasgitguy-co/LvW-Clone(-GGUF,-MLX)
- [x] PUBLISHED 2026-12-08: github.com/Gitguy268/lvw-clone, HF LvW-Clone / -GGUF / -MLX, webia PR #3
- [x] benchmark sweep 2026-12-08 (ledger: bench-sweep/ledger.json; summary in bench-sweep/README.md). All todo items got a `## Benchmark` card section or were found to already have numbers. Lucas-Image quality not measured (sd.cpp build denied); wiki-model MLX rope_theta config fixed on HF.

## 2026-12-08 findings and decisions
- r1 (SPK 0.5, lr 3e-5) STOPPED at step 750 (val spk 0.317→0.283, raw noisy 0.274; would not cross by 3000). r1@750 = runs/r1/best, not a finished model.
- 12-item probe (libritts-musan, 0-10 dB), WavLM SIM / DNSMOS of clones:
  embedding: noisy 0.927, inworld 0.910, r1 0.919, clean 0.932 (DNSMOS 3.18-3.26, flat)
  reference: noisy 0.900, inworld 0.887, r1 0.858, clean 0.909 (DNSMOS 3.15-3.22)
  → ZONOS3 is robust to this noise; embedding mode beats its default reference mode everywhere; cleaners lower SIM.
  Decision rule (set before looking further): a cleaner is worth defaulting on only where clean − noisy SIM ≥ 0.02
  or DNSMOS gap ≥ 0.2. Neither mode meets it at 0-10 dB → added held-out set libritts-musan-harsh
  (-5..5 dB + synthetic reverb, seed 1209), built before any cleaner was run on it. Both sets are reported.
- Shipping path: embedding mode. Gate G1-G3 stay as written (G1 currently fails on the probe).
- r2: init r1/best, SPK 2.5, peak lr 1e-4, accum 2, 1500 steps, best = lowest val spk with distance ≤ 1.03× step 0.
- r2 FINISHED 2026-12-08 15:35 (1500/1500 steps). val spk 0.283 → 0.262 (raw noisy 0.274) at steps 500-1500, distance 0.264 → 0.276 (+4.4%).
  The pre-set cap (distance ≤ 1.03× step 0 = 0.272) excluded every checkpoint, so runs/r2/best is still the init (r1@750).
  Decision (made before any test-set eval of r2): the released model is the finished schedule, runs/r2/final (step 1500);
  the cap miss is stated on the card. No checkpoint picking on the eval sets.
- Eval r2 final (embedding, 48 refs each): standard SIM noisy 0.9371 / inworld 0.9270 / lvw 0.9361 / clean 0.9380; harsh 0.9108 / 0.8538 / 0.8979 / 0.9478.
  Gate: G1 FAIL on both sets (not above noisy), G1b/G2/G3 pass. Harsh WER noisy 6.12% → lvw 4.74%. results/*-embedding-r2.json.
- Formats: MLX 66.4 dB min, GGUF f32 65.9, f16 63.5 vs torch CPU (results/formats.json).
- G4 PASS: cleaner GGUF on WebGPU + ZONOS3 web engine cloned 4 clips in headless Chromium via webia-serve (results/browser.json).
- webia: cleaner OFF by default (cleanSample pref false).
