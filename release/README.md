---
license: apache-2.0
base_model: Lucasgitguy-co/RE-USE-Lite-Inworld
pipeline_tag: audio-to-audio
library_name: pytorch
language:
- en
tags:
- speech-enhancement
- voice-cloning
- speaker-embedding
- zonos3
- re-use
datasets:
- JacobLinCool/VoiceBank-DEMAND-16k
- mythicinfinity/libritts_r
---

# LvW-Clone cleaner

LvW-Clone pairs a small speech cleaner with Zyphra's ZONOS3-Mini voice cloning. The cleaner is a fine-tune of [RE-USE-Lite-Inworld](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld) (4 SEMamba blocks, 2,382,659 parameters), trained to keep the voice in a noisy sample intact for ZONOS3-Mini's speaker encoder, not only to remove the noise. ZONOS3-Mini itself is unchanged and is not part of this repository.

Release gate: FAILED. Cloning from the cleaned sample did not beat cloning from the noisy sample on speaker similarity, on either test set. It does beat RE-USE-Lite-Inworld, the cleaner it started from, by a clear margin, and on the harsh set it lowers the word error rate of the clones. Read the results before you switch it on. In [webia](https://github.com/Gitguy268/webia) it is off by default.

Not affiliated with or endorsed by Zyphra, NVIDIA or Inworld.

## Files

| File | What it is |
| --- | --- |
| `model.safetensors`, `config.json` | Cleaner weights (fp32) |
| `inference.py`, `models/`, `reuse_lite/` | Standalone PyTorch inference (CUDA, MPS or CPU) |
| `evaluation/` | Per-clip scores for both test sets and the format parity report |
| `training/` | Training script, speaker loss code, validation history of both runs, project log |
| `samples/` | Noisy reference, cleaned reference and the clones made from each |

The same weights in other formats: [LvW-Clone-GGUF](https://huggingface.co/Lucasgitguy-co/LvW-Clone-GGUF) (audio.cpp, also in the browser with WebGPU) and [LvW-Clone-MLX](https://huggingface.co/Lucasgitguy-co/LvW-Clone-MLX) (mlx-audio).

## Use

```sh
python -m pip install -r requirements.txt
python inference.py noisy-sample.wav -o cleaned
```

Then give the cleaned file to ZONOS3-Mini as the speaker sample. With the server from the [ZONOS3-Mini repository](https://github.com/Zyphra/ZONOS3-Mini), send `speaker_mode: "embedding"` and the cleaned audio as `speaker_audio_base64` to `/v2/generate`. The [GitHub project](https://github.com/Gitguy268/lvw-clone) has a `clone` command that does both steps.

## Training

ZONOS3-Mini can clone in two ways: from a 192-dimension speaker embedding (MECT-B2, `ownmect_s2`) or from the codec tokens of the reference audio. In a 12-clip probe embedding mode gave higher speaker similarity than reference mode for every kind of sample, so the cleaner targets embedding mode.

The loss is the RE-USE enhancement distance plus a speaker term, `1 - cos(MECT(cleaned), MECT(clean))`, through ZONOS3-Mini's frozen speaker encoder. Data was VoiceBank-DEMAND 16 kHz with the degradations of the original RE-USE Lite project. Training ran on an Apple M4 with 16 GB, on MPS, with gradient checkpointing per Mamba block.

| Run | Start | Speaker weight | Peak LR | Batch | Steps |
| --- | --- | ---: | ---: | --- | ---: |
| r1 | RE-USE-Lite-Inworld | 0.5 | 3e-5 | 2 | 750 of 3,000 (stopped) |
| r2 | r1 step 750 | 2.5 | 1e-4 | 2, accumulated twice | 1,500 of 1,500 |

I stopped r1 by hand because its speaker loss fell too slowly to pass the noisy input before the end. The released weights are the last step of r2. On the validation crops the speaker loss went from 0.317 (RE-USE-Lite-Inworld) to 0.262, below the 0.274 of the noisy crops themselves. The enhancement distance rose from 0.264 to 0.276 (4.4%). That is over the 3% limit I had set for picking a checkpoint, so no checkpoint passed that rule; I released the finished run rather than the starting weights, and no checkpoint was picked on test scores.

## Results

Each test set has 48 reference clips from 24 LibriTTS-R test-clean speakers, mixed with MUSAN noise. The harsh set also adds a synthetic room and was built before any cleaner ran on it. For each reference ZONOS3-Mini (MLX, embedding mode, fixed seed) speaks a different sentence by the same speaker. Similarity is the WavLM-base-plus-sv cosine between the clone and the original clean reference; ZONOS3-Mini's own encoder was not used for scoring. WER is Whisper large-v3-turbo, greedy. DNSMOS overall is measured on the clones.

Standard set, 0 to 10 dB SNR:

| Sample given to ZONOS3-Mini | Similarity | WER | DNSMOS |
| --- | ---: | ---: | ---: |
| Noisy | 0.9371 | 2.74% | 3.216 |
| Cleaned by RE-USE-Lite-Inworld | 0.9270 | 3.12% | 3.245 |
| Cleaned by LvW-Clone | 0.9361 | 3.48% | 3.239 |
| Original clean recording | 0.9380 | 2.33% | 3.271 |
| Clean recording through LvW-Clone | 0.9384 | 3.64% | 3.303 |

Harsh set, -5 to 5 dB SNR plus reverb:

| Sample given to ZONOS3-Mini | Similarity | WER | DNSMOS |
| --- | ---: | ---: | ---: |
| Noisy | 0.9108 | 6.12% | 2.595 |
| Cleaned by RE-USE-Lite-Inworld | 0.8538 | 5.58% | 2.903 |
| Cleaned by LvW-Clone | 0.8979 | 4.74% | 2.900 |
| Original clean recording | 0.9478 | 3.48% | 3.316 |
| Clean recording through LvW-Clone | 0.9298 | 4.54% | 3.287 |

In the last row ZONOS3-Mini returned an empty clip for one of the 48 samples. It counts as a failure (similarity 0, WER 100%); without it that row's similarity is about 0.95.

Bootstrap 95% intervals for the similarity difference:

| Set | LvW-Clone minus noisy | LvW-Clone minus RE-USE-Lite-Inworld |
| --- | --- | --- |
| Standard | -0.0086 to +0.0078 | +0.0006 to +0.0188 |
| Harsh | -0.0299 to +0.0025 | +0.0238 to +0.0664 |

Gate, fixed before the evaluation:

| Check | Standard | Harsh |
| --- | --- | --- |
| G1 similarity above noisy | fail | fail |
| G1 similarity at least RE-USE-Lite-Inworld | pass | pass |
| G2 WER at most noisy plus 1 point | pass | pass |
| G3 clean samples keep 98% of their similarity | pass | pass |
| G4 runs in Chromium with WebGPU | pass | |

G4 was checked in headless Chromium on an Apple M4: the f16 GGUF cleaned four samples through audio.cpp WebAssembly on WebGPU (1.3 to 4.4 s each), then ZONOS3-Mini's web engine cloned the voices (0.5 to 2.3 s each). The browser cleaner output is 28 to 46 dB from PyTorch's (`evaluation/browser.json`).

In short, ZONOS3-Mini's speaker embedding already copes well with this noise. A general enhancer (RE-USE-Lite-Inworld) costs similarity; LvW-Clone costs much less. On very noisy samples it makes the clones easier to understand (WER 6.1% to 4.7%) for a small loss in similarity. With 48 clips per set, differences under about 0.01 are within noise.

## Formats

MLX and GGUF against PyTorch on CPU, eight test clips, signal-to-difference ratio (higher is closer):

| Format | Minimum | Mean |
| --- | ---: | ---: |
| MLX fp32 | 66.4 dB | 72.1 dB |
| GGUF f32 (audio.cpp) | 65.9 dB | 74.5 dB |
| GGUF f16 (audio.cpp) | 63.5 dB | 64.4 dB |

## Limits

English test speech only, 24 speakers. Measured with ZONOS3-Mini in embedding mode; in reference mode the r1 cleaner lowered similarity in the 12-clip probe (0.858 against 0.900 for the noisy sample). Not tested on music, overlapping speakers or phone audio. Only clone a voice with the consent of the person it belongs to.

## Licence and credits

Apache-2.0. The weights derive from NVIDIA's RE-USE (OpenMDW-1.1, copy in `LICENSE-OpenMDW`). `NOTICE` lists every source, including ZONOS3-Mini (weights Apache-2.0, code MIT, Zyphra), whose speaker encoder was a frozen loss during training, and audio.cpp for the GGUF files.

Copyright 2026 Lucas Van De Weerd.
