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

# v2: noise-robust speaker encoder (started 2027-01-01)

Asked 2027-01-01: make LvW-Clone better with Inworld v1.5, NVIDIA RE-USE or anything else; stop if nothing is projected to improve.

Finding from the December scores: a cleaner can only hurt. In embedding mode ZONOS3 hears nothing but the 192-number embedding, and
every cleaner moves that further from the clean one (cosine to clean, harsh set: noisy 0.707, v1 0.644, Lite-Inworld 0.522).
So v2 trains the encoder itself: teacher = original MECT-B2 on the clean crop, student = same network on a damaged copy.
Same tensors, so it replaces `spk-encoder.gguf` and no cleaner is needed. 0-10 dB noise has almost no headroom (0.937 vs 0.938).

Pilot rule (set before the pilot): on validation voices and noises, harsh cosine +0.05 or more and clean 0.98 or more, otherwise stop.

Gate, fixed 2027-01-01 before any clone was made with the new encoder:
- E1 new set (libritts-other, 99 clips, 33 unseen speakers): similarity above noisy, 95% interval of the paired difference above 0
- E2 similarity above noisy on the December harsh set and not more than 0.002 below on the December standard set
- E3 WER at most noisy + 0.5 point on the new set
- E4 no harm: clean samples keep 99% of their similarity, WER at most + 0.5 point
- E5 similarity at least that of every cleaner tested (v1, NVIDIA RE-USE, Inworld v1.5) on the new set
The released weights are the last step of the schedule. No choice of checkpoint on test scores. Publish only if E1 and E4 pass
(the user asked to stop when it does not improve).

Pilot 1 (lr 2e-4, runs/enc-pilot): stopped by hand at step 100 of 400, everything got worse (clean 0.847, mild 0.685, harsh 0.537;
start 1.0 / 0.834 / 0.649). MPS gradients equal the CPU's (cosine 0.9999998), so the cause is the learning rate: on one fixed batch
2e-4 falls first, 2e-5 climbs at once. Pilot 2: lr 2e-5, same rule. All choices use validation voices, never a test set.

Pilot 2 (lr 2e-5, batch 8, 400 steps) PASSED: harsh 0.625 -> 0.689, mild 0.834 -> 0.857, clean 0.991 (validation).
Full run: runs/enc2, lr 3e-5, batch 12, 4000 steps, log logs/enc2.log, started 2027-01-01 02:05 on the M4. Same command resumes it:
`python -m lvw_clone.train_encoder --out runs/enc2 --batch 12 --lr 3e-5 --steps 4000 --memory .5`
Then: clean_refs reuse|isolator, eval_clone embed|tts|score with --tag enc2, encoder_gate. Modal is not used (credit reserved for stems and speech).

runs/enc2 (lr 3e-5) stopped by hand at step 500 of 4000: validation fell between step 250 and 500 (harsh 0.669 -> 0.646, clean 0.971 -> 0.962).
runs/enc3: starts from pilot 2, lr 1e-5, beta2 0.999, running mean of the weights (0.998), no checkpointing with 4 s pieces (20% faster).
Same gate. The release is the running mean at the last step. Resume with the same command:
`python -m lvw_clone.train_encoder --init runs/enc-pilot2/model.pt --out runs/enc3 --batch 12 --steps 3000 --memory .5`
Resume was broken before enc3 (NumPy learning rate in the checkpoint), fixed and tested 2027-01-01.

runs/enc3 paused at step 500 (03:47): harsh 0.694, mild 0.857, clean 0.990, hardly above pilot 2. Before more hours: a clone test on a
development set (evalset/dev-room, LibriTTS-R dev.clean speakers, validation noises and rooms, -5..5 dB) to see if a better embedding gives
better clones. Choices may be made on this set. The gate sets stay unseen.

Dev set (evalset/dev-room, 48 clips, 18 speakers; similarity / WER / DNSMOS), encoder = enc3 step 500:
noisy 0.885 / 6.7% / 2.59, Inworld v1.5 0.903 / 3.2% / 3.08, NVIDIA RE-USE 0.922 / 2.9% / 3.25, new encoder 0.936 / 2.7% / 3.31,
clean 0.954 / 2.6% / 3.33, clean through the new encoder 0.954 / 2.5% / 3.33. Pilot 2: 0.927 (step 500 is +0.010, interval -0.001..0.025).
Decision: resume enc3 to step 3000. The release stays the running mean at the last step, then the gate sets, once.

enc3 FINISHED 2027-01-01 07:28, 3000/3000: clean 0.989, mild 0.855, harsh 0.703 (validation). Exported to out/encoder. The reinstalled voice
engine reproduces four December clips bit for bit. Gate run: scripts/eval_encoder.sh, log logs/gate-v2.log.

GATE v2 (enc3 step 3000) FAILED 2027-01-01: E1 fail (new set similarity 0.9055 vs noisy 0.9123, interval -0.031..0.012), E5 fail (RE-USE 0.928),
E2/E3/E4 pass (December harsh 0.911 -> 0.942, WER 6.1 -> 2.8%). One empty clone counts as 0 and costs about 0.0095. Not published.
libritts-other is used up as a test set from here on: it may be studied, and any later version needs a fresh gate set.

2027-01-01, development on dev-room and libritts-other, 3 clones per voice (eval_voices.py), similarity minus noisy:
new encoder +0.034 / -0.004, RE-USE + original encoder +0.031 / +0.013, fuse-old (mean of new(noisy) and old(RE-USE)) +0.042 / +0.012.
On mild noise the new encoder pulls voices to the average (0.911 vs 0.936) although its cosine to the clean embedding is higher.
Next candidates: half (weights halfway), pair, trio, half-fuse.

Second round on dev-room / libritts-other: pair 0.920 / -, half-fuse 0.929 / - (dropped), trio 0.930 / 0.926, half-noisy 0.924 / 0.918,
fuse-old 0.936 / 0.928 (noisy 0.894 / 0.915, RE-USE alone 0.925 / 0.928, clean 0.957 / 0.948).
Candidates: FULL = fuse-old = mean of new encoder(noisy) and original encoder(RE-USE(noisy)). LIGHT = half = weights halfway, one file.

Gate 3, fixed 2027-01-01 09:30 before evalset/gate-other was built (33 dev.other speakers, unused noises and rooms, 3 clones per clip):
- F1 FULL similarity above noisy, 95% interval (resampled speakers) above 0
- F2 FULL WER at most noisy + 0.5 point
- F3 FULL on clean samples: 99% of the similarity, WER at most + 0.5 point
- F4 FULL similarity at least that of RE-USE alone (otherwise the trained part adds nothing) and of the v1 cleaner
- L1-L3: F1-F3 for LIGHT
FULL is published if F1-F4 pass, LIGHT if L1-L3 pass. Nothing is published otherwise. One run.

2027-01-01: the user allowed Modal for the rest of the training and cancelled LvW-Stems v2 and RE-USE v2.

Cloud: A100-40GB 1.69 s/step at batch 48 (144 s of audio). Runs enc4a (contrast 0.2) and enc4b (contrast 1.0), 3000 steps, from enc3, started 10:32, at most $5.08 each.
Choice between them and v2 on dev-room and libritts-other only; a winner needs a fresh gate set. Logs logs/modal-enc4*.log, weights on Modal volume lvw-clone /runs.

## 2027-01-01, cloud runs finished, local work paused

- 10:55: the user asked to pause gate 3 on the Mac. The scoring was suspended (SIGSTOP), nothing was changed. At about 12:20 the suspended process was ended because the Mac ran low on memory. Every part except half-clean was already scored and saved; gate3.py has not run. The idle MLX server was stopped too. old-reuse is scored: sim .9295, WER .0327, DNSMOS 3.280.
- enc4a (contrast 0.2) and enc4b (contrast 1.0) both reached step 3000. Validation cosine clean/mild/harsh: enc4a .975/.843/.693, enc4b .956/.820/.662, against .989/.855/.703 for enc3. Both are lower than enc3 on this measure. It does not predict clone quality well, so dev clones decide. Not run yet: needs the Mac GPU.

## 2027-01-01 15:20, tests move to Modal (user request), rules fixed before any cloud result

- Gate 3: the clones stay the ones made on the Mac. The missing half-clean is scored on Modal. All eight conditions are scored there too, as a cross-check (OpenAI Whisper turbo instead of its MLX port). The verdict uses the seven Mac scores plus half-clean from Modal, and a version passes only if the all-Modal scores give the same verdict.
- enc4a and enc4b against enc3 on dev-room and libritts-other together (147 clips, 3 clones), every clone made on Modal with the same GGUF files on Zyphra's C++ server. A cloud encoder replaces enc3 in FULL (fuse-old) or LIGHT (half-noisy) only if its similarity is higher with the speaker interval above 0 and its WER is at most 0.3 points higher. It then needs a fresh gate. Otherwise enc3 stays.
- old-noisy, old-reuse and old-clean are cloned on Modal as well, to check that the C++ server gives the same picture as the Mac.

GATE 3 PASSED 2027-01-01 for both versions, F1-F4 and L1-L3, with the same verdict from the all-Modal scores (results/gate3.json, gate3-cloud.json; 32 speakers,
not 33 as written above). FULL is called "robust" and LIGHT "light" in the release. Both are published. evalset/gate-other is used up.

Published 2027-01-01: HF Lucasgitguy-co/LvW-Clone (encoder/), GitHub PR #3. Checked on a clean Modal machine from the live files: the robust and light voices equal the
gate's (cosine 0.99998 or higher), and all 6 clones say the right words.

Cloud encoders: NONE WINS, enc3 stays (results/cloud-encoders.json, 147 clips, 3 clones, all cloned and scored on Modal). Against enc3, similarity and WER:
LIGHT enc4a +0.0028 (-0.0016..0.0079) / +1.1 points, enc4b +0.0056 (0.0014..0.0109) / +1.3; FULL enc4a +0.0033 (-0.0028..0.0114) / +0.6, enc4b +0.0029
(-0.0053..0.0116) / +2.3. The rule allowed at most +0.3. The contrastive loss keeps voices apart but costs intelligibility.
The C++ server answers 500 for some voice and seed pairs, every time. These count as failed clones, like the empty clips of the MLX server.
