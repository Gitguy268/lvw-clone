<div align="center">

# LvW-Clone

Better voice clones from noisy and echoing samples with ZONOS3-Mini, trained on a MacBook Air M4.

[Model](https://huggingface.co/Lucasgitguy-co/LvW-Clone) · [GGUF](https://huggingface.co/Lucasgitguy-co/LvW-Clone-GGUF) · [MLX](https://huggingface.co/Lucasgitguy-co/LvW-Clone-MLX) · [Results](#results) · [Version 1](#version-1-the-cleaner) · [Reproduce](#reproduce)

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Parameters](https://img.shields.io/badge/parameters-11.3M-informational) ![Gate](https://img.shields.io/badge/v2%20release%20gate-passed-brightgreen)

</div>

ZONOS3-Mini (Zyphra) clones a voice from a short sample. In speaker-embedding mode it knows that voice only as 192 numbers from its speaker encoder. Version 2 trains that encoder to give the same answer on a damaged sample as on a clean one.

Not affiliated with or endorsed by Zyphra, NVIDIA or Inworld.

## Results

96 damaged samples from 32 unseen LibriTTS-R speakers, three clones each. Similarity is WavLM speaker similarity to the clean recording.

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

Most of the gain comes from echoing samples, and in robust mode from phone samples too; with plain noise there is little to win. An earlier gate, for the trained encoder on its own, failed. The [model card](https://huggingface.co/Lucasgitguy-co/LvW-Clone) has the intervals, the gates and the training. Per-clip scores are in `results/gate3.json`.

## Use

Light: one file in place of ZONOS3-Mini's own speaker encoder, for the MLX and C++ servers. Nothing else changes, and clean samples keep their quality.

```sh
hf download Lucasgitguy-co/LvW-Clone encoder/lvw-clone-encoder-light.gguf --local-dir .
python -m zonos3_mlx gguf/backbone-ptq.gguf --spk-encoder encoder/lvw-clone-encoder-light.gguf
```

The CUDA server takes `encoder/lvw-clone-encoder-light-registry.json` through `ZONOS3_SPEAKER_ENCODER_REGISTRY`.

Robust: the trained encoder hears the noisy sample, ZONOS3-Mini's own encoder hears it after [NVIDIA RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), and the server gets the mean of the two voices. It needs the [install](#install) below, a ZONOS3-Mini checkout and any running server:

```sh
ZONOS3_DIR=/path/to/ZONOS3-Mini python -m lvw_clone.cli clone --robust --ref noisy.wav --text "Hello there." -o speech.wav
```

## Version 1: the cleaner

A noisy sample is the common case, so I fine-tuned [RE-USE-Lite-Inworld](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld) to clean samples in a way that keeps the voice intact for ZONOS3-Mini's speaker encoder: the loss includes the distance between speaker embeddings of the cleaned and the clean sample, through the frozen ZONOS3-Mini encoder.

The release gate failed. ZONOS3-Mini's speaker embedding turned out to cope well with noise on its own, and cloning from the cleaned sample did not beat cloning from the noisy one on speaker similarity. The cleaner is much better for cloning than the general enhancer it started from, and on very noisy samples it lowers the word error rate of the clones. In webia it is an option, off by default.

48 noisy samples from 24 LibriTTS-R speakers per set, cloned by ZONOS3-Mini in speaker-embedding mode. Similarity is WavLM speaker similarity to the original clean recording.

| Sample given to ZONOS3-Mini | Standard (0 to 10 dB) | Harsh (-5 to 5 dB, reverb) | Harsh WER |
| --- | ---: | ---: | ---: |
| Noisy | 0.9371 | 0.9108 | 6.12% |
| Cleaned by RE-USE-Lite-Inworld | 0.9270 | 0.8538 | 5.58% |
| Cleaned by LvW-Clone | 0.9361 | 0.8979 | 4.74% |
| Original clean recording | 0.9380 | 0.9478 | 3.48% |

<details>
<summary>Gate, intervals, formats and browser test</summary>

| Check | Standard | Harsh |
| --- | --- | --- |
| G1 similarity above noisy | fail | fail |
| G1 similarity at least RE-USE-Lite-Inworld | pass | pass |
| G2 WER at most noisy plus 1 point | pass | pass |
| G3 clean samples keep 98% of their similarity | pass | pass |
| G4 runs in Chromium with WebGPU | pass | |

Bootstrap 95% interval of LvW-Clone minus noisy: -0.0086 to +0.0078 (standard), -0.0299 to +0.0025 (harsh). LvW-Clone minus RE-USE-Lite-Inworld: +0.0006 to +0.0188 and +0.0238 to +0.0664.

MLX and GGUF against PyTorch: MLX 66.4 dB minimum, GGUF f32 65.9 dB, GGUF f16 63.5 dB. In headless Chromium on an M4 the f16 GGUF cleans a 3 to 11 s sample in 1.3 to 4.4 s through audio.cpp on WebGPU, and ZONOS3-Mini's web engine then clones it in 0.5 to 2.3 s.

Every number, the per-clip scores and the training history are on the [model card](https://huggingface.co/Lucasgitguy-co/LvW-Clone) and in `results/`.

</details>

## Install

```sh
git clone https://github.com/Gitguy268/lvw-clone && cd lvw-clone
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Clean a sample (the weights come from Hugging Face on first use):

```sh
python -m lvw_clone.cli clean noisy-sample.wav -o cleaned.wav
```

Clone a voice with a running ZONOS3-Mini server from [its repository](https://github.com/Zyphra/ZONOS3-Mini) (MLX, ggml and SGLang servers share one API):

```sh
python -m lvw_clone.cli clone --ref sample.wav --text "Hello there." -o speech.wav --server http://127.0.0.1:1919
```

Add `--robust` for a noisy or echoing sample, or `--clean` to run the version 1 cleaner on it first.

## Reproduce

Version 2: `lvw_clone/encoder_data.py` prepares the data, `train_encoder.py` trains, `scripts/export_encoder.py` writes the files, `encoder_gateset.py` and `scripts/gate3.sh` are the gate. `cloud.py` runs training and tests on Modal.

`run.sh` holds every step of version 1. It expects about 20 GB free and an Apple silicon Mac; training takes about 3 hours on an M4.

| Stage | What it does |
| --- | --- |
| `bash run.sh setup` | venvs, the ZONOS3-Mini checkout and files, RE-USE-Lite-Inworld |
| `bash run.sh train` | r1 (750 steps), then r2 (1,500 steps) on MPS |
| `bash run.sh eval` | both test sets, cleaned, cloned by the ZONOS3-Mini MLX server, scored |
| `bash run.sh export` | the Hugging Face folder |
| `bash run.sh convert` | MLX and GGUF f32/f16 |
| `bash run.sh check` | every format against PyTorch on CPU |

Training data is VoiceBank-DEMAND as prepared by [re-use-lite](https://github.com/Gitguy268/re-use-lite) (`LVW_DATA` points to it). `PROGRESS.md` is the project log, including the probes and decisions along the way.

## Licence

Apache-2.0, see `LICENSE`. The v2 encoders are modified copies of ZONOS3-Mini's speaker encoder (Zyphra, Apache-2.0). The cleaner weights derive from NVIDIA's RE-USE under OpenMDW-1.1 (`LICENSE-OpenMDW`). `NOTICE` lists every source. Copyright 2026-2027 Lucas Van De Weerd.
