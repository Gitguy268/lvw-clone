---
license: apache-2.0
base_model:
- Zyphra/ZONOS3-Mini
- Lucasgitguy-co/RE-USE-Lite-Inworld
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
- google/fleurs
---

# LvW-Clone

Better voice clones from noisy and echoing samples with Zyphra's [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini). Version 2 (January 2027) is a noise-robust speaker encoder that passed its release gate. Version 1 (December 2026) is a small speech cleaner that did not, and stays available below.

Not affiliated with or endorsed by Zyphra, NVIDIA or Inworld.

## Version 2: a speaker encoder that hears through noise

In speaker-embedding mode ZONOS3-Mini knows a voice only as 192 numbers from its speaker encoder. Version 2 trains that encoder instead of cleaning the audio in front of it: Zyphra's encoder on the clean recording is the teacher, and the same network learns to give the same answer on a damaged copy. There are two ways to use it.

Light: one file in place of ZONOS3-Mini's own speaker encoder, for the MLX and C++ servers. Nothing else changes, and clean samples keep their quality.

```sh
hf download Lucasgitguy-co/LvW-Clone encoder/lvw-clone-encoder-light.gguf --local-dir .
python -m zonos3_mlx gguf/backbone-ptq.gguf --spk-encoder encoder/lvw-clone-encoder-light.gguf
```

The CUDA server takes `encoder/lvw-clone-encoder-light-registry.json` through `ZONOS3_SPEAKER_ENCODER_REGISTRY`.

Robust: the trained encoder hears the noisy sample, ZONOS3-Mini's own encoder hears it after [NVIDIA RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), and the server gets the mean of the two voices. It runs from the [GitHub project](https://github.com/Gitguy268/lvw-clone), next to a ZONOS3-Mini checkout and any running server:

```sh
ZONOS3_DIR=/path/to/ZONOS3-Mini python -m lvw_clone.cli clone --robust --ref noisy.wav --text "Hello there." -o speech.wav
```

### Results

96 samples from 32 LibriTTS-R dev.other speakers, a third each with noise, as a phone call, and in a real room with noise. Speakers, noises and rooms were not used in training or for any choice. ZONOS3-Mini speaks a different sentence by the same speaker, three times per sample. Similarity is the WavLM-base-plus-sv cosine to the clean recording, WER is Whisper large-v3-turbo.

| Voice given to ZONOS3-Mini | Similarity | WER | DNSMOS |
| --- | ---: | ---: | ---: |
| Noisy sample, as it is | 0.9221 | 4.67% | 3.105 |
| Cleaned by the v1 cleaner | 0.9228 | 4.42% | 3.091 |
| Cleaned by NVIDIA RE-USE | 0.9295 | 3.27% | 3.280 |
| v2 light encoder on the noisy sample | 0.9306 | 4.01% | 3.216 |
| v2 robust mode on the noisy sample | 0.9344 | 3.15% | 3.286 |
| Clean recording, as it is | 0.9454 | 3.23% | 3.328 |
| v2 light encoder on the clean recording | 0.9471 | 3.04% | 3.328 |
| v2 robust mode on the clean recording | 0.9453 | 2.95% | 3.323 |

| Difference in similarity | Mean and 95% interval |
| --- | --- |
| Robust minus noisy | +0.0123 (+0.0052 to +0.0200) |
| Robust minus RE-USE | +0.0048 (+0.0005 to +0.0094) |
| Robust minus v1 cleaner | +0.0115 (+0.0077 to +0.0155) |
| Light minus noisy | +0.0085 (+0.0026 to +0.0154) |
| Light minus RE-USE | +0.0011 (-0.0052 to +0.0077) |

The intervals resample speakers. Word errors in robust mode are 1.5 points below the noisy sample (0.4 to 2.9). The light version's drop of 0.7 points is within the margin of error.

| Damage | Noisy | RE-USE | Light | Robust | Clean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Noise | 0.9459 | 0.9447 | 0.9481 | 0.9461 | 0.9483 |
| Phone | 0.9133 | 0.9258 | 0.9154 | 0.9255 | 0.9454 |
| Room echo and noise | 0.9071 | 0.9181 | 0.9283 | 0.9314 | 0.9425 |

Most of the gain comes from echoing samples, and for the robust mode also from phone samples. With plain noise there is almost nothing to win: the noisy sample already clones about as well as the clean one.

Release gate: passed, with the rules fixed before this test set was made (`training/PROGRESS.md`). Both versions had to beat the noisy sample with the interval above 0, keep word errors within half a point, and leave clean samples alone; the robust mode also had to match RE-USE alone. Two sets of scores, one from a Mac and one from an Nvidia machine, gave the same verdict.

An earlier gate failed. The fully trained encoder on its own scored 0.9055 on another set of 99 samples, below the noisy sample (0.9123) and RE-USE (0.9280), because with little noise it pulls voices towards the average (`evaluation/encoder-v2.json`). That is why it is not offered on its own: the light version stays halfway between Zyphra's weights and the trained ones, and the robust mode averages it with RE-USE.

### Training

11.3M parameters, 3,000 steps of batch 12 on an Apple M4, learning rate 1e-5, after a 400-step pilot. The release is the running mean of the weights at the last step. Speech: LibriTTS-R train.clean.360, VoiceBank and the FLEURS dev split in 15 languages. Damage: MUSAN and DEMAND noise, other voices, measured and simulated rooms, band limits and clipping.

Two further runs on an A100 added a contrastive loss to keep voices apart. On 147 development samples they scored up to 0.006 higher in similarity and made 0.6 to 2.3 points more word errors, so they were not released (`evaluation/cloud-encoders.json`).

## Version 1: the cleaner

Version 1 pairs a small speech cleaner with Zyphra's ZONOS3-Mini voice cloning. The cleaner is a fine-tune of [RE-USE-Lite-Inworld](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld) (4 SEMamba blocks, 2,382,659 parameters), trained to keep the voice in a noisy sample intact for ZONOS3-Mini's speaker encoder, not only to remove the noise. ZONOS3-Mini itself is unchanged.

Release gate: FAILED. Cloning from the cleaned sample did not beat cloning from the noisy sample on speaker similarity, on either test set. It does beat RE-USE-Lite-Inworld, the cleaner it started from, by a clear margin, and on the harsh set it lowers the word error rate of the clones. Read the results before you switch it on. In [webia](https://github.com/Gitguy268/webia) it is off by default.

## Files

| File | What it is |
| --- | --- |
| `encoder/lvw-clone-encoder-light.gguf` | v2 light encoder for the MLX and C++ servers |
| `encoder/lvw-clone-encoder-light.pth`, `-registry.json` | v2 light encoder for the CUDA server |
| `encoder/lvw-clone-encoder.pth`, `-registry.json` | v2 trained encoder, used by the robust mode |
| `model.safetensors`, `config.json` | v1 cleaner weights (fp32) |
| `inference.py`, `models/`, `reuse_lite/` | Standalone PyTorch inference (CUDA, MPS or CPU) |
| `evaluation/` | Scores of every test (`gate3.json` is version 2, per clip) and the format parity report |
| `training/` | Training scripts, validation histories, project log |
| `samples/` | Noisy reference, cleaned reference and the clones made from each |

The cleaner in other formats: [LvW-Clone-GGUF](https://huggingface.co/Lucasgitguy-co/LvW-Clone-GGUF) (audio.cpp, also in the browser with WebGPU) and [LvW-Clone-MLX](https://huggingface.co/Lucasgitguy-co/LvW-Clone-MLX) (mlx-audio).

## Use the cleaner

```sh
python -m pip install -r requirements.txt
python inference.py noisy-sample.wav -o cleaned
```

Then give the cleaned file to ZONOS3-Mini as the speaker sample. With the server from the [ZONOS3-Mini repository](https://github.com/Zyphra/ZONOS3-Mini), send `speaker_mode: "embedding"` and the cleaned audio as `speaker_audio_base64` to `/v2/generate`. The [GitHub project](https://github.com/Gitguy268/lvw-clone) has a `clone` command that does both steps.

## Training the cleaner

ZONOS3-Mini can clone in two ways: from a 192-dimension speaker embedding (MECT-B2, `ownmect_s2`) or from the codec tokens of the reference audio. In a 12-clip probe embedding mode gave higher speaker similarity than reference mode for every kind of sample, so the cleaner targets embedding mode.

The loss is the RE-USE enhancement distance plus a speaker term, `1 - cos(MECT(cleaned), MECT(clean))`, through ZONOS3-Mini's frozen speaker encoder. Data was VoiceBank-DEMAND 16 kHz with the degradations of the original RE-USE Lite project. Training ran on an Apple M4 with 16 GB, on MPS, with gradient checkpointing per Mamba block.

| Run | Start | Speaker weight | Peak LR | Batch | Steps |
| --- | --- | ---: | ---: | --- | ---: |
| r1 | RE-USE-Lite-Inworld | 0.5 | 3e-5 | 2 | 750 of 3,000 (stopped) |
| r2 | r1 step 750 | 2.5 | 1e-4 | 2, accumulated twice | 1,500 of 1,500 |

I stopped r1 by hand because its speaker loss fell too slowly to pass the noisy input before the end. The released weights are the last step of r2. On the validation crops the speaker loss went from 0.317 (RE-USE-Lite-Inworld) to 0.262, below the 0.274 of the noisy crops themselves. The enhancement distance rose from 0.264 to 0.276 (4.4%). That is over the 3% limit I had set for picking a checkpoint, so no checkpoint passed that rule; I released the finished run rather than the starting weights, and no checkpoint was picked on test scores.

## Results of the cleaner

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

All test speech is English, so other languages are untested although the encoder heard 15 in training. Version 2 has been tested with the MLX and C++ servers, not in the browser. Measured with ZONOS3-Mini in embedding mode; in reference mode the r1 cleaner lowered similarity in the 12-clip probe (0.858 against 0.900 for the noisy sample). Not tested on music, overlapping speakers or phone audio. Only clone a voice with the consent of the person it belongs to.

## Licence and credits

Apache-2.0. The v2 encoders are modified copies of the speaker encoder in ZONOS3-Mini (Zyphra, Apache-2.0). The cleaner weights derive from NVIDIA's RE-USE (OpenMDW-1.1, copy in `LICENSE-OpenMDW`). `NOTICE` lists every source, including ZONOS3-Mini (weights Apache-2.0, code MIT, Zyphra), whose speaker encoder was a frozen loss during training, and audio.cpp for the GGUF files.

Copyright 2026-2027 Lucas Van De Weerd.
