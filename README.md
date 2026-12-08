<div align="center">

# LvW-Clone

A small speech cleaner tuned for ZONOS3-Mini voice cloning, trained on a MacBook Air M4. Runs in [webia](https://github.com/Gitguy268/webia), in the browser.

[Model](https://huggingface.co/Lucasgitguy-co/LvW-Clone) · [GGUF](https://huggingface.co/Lucasgitguy-co/LvW-Clone-GGUF) · [MLX](https://huggingface.co/Lucasgitguy-co/LvW-Clone-MLX) · [Results](#results) · [Reproduce](#reproduce)

![License](https://img.shields.io/badge/license-Apache--2.0-blue) ![Parameters](https://img.shields.io/badge/parameters-2.38M-informational) ![Gate](https://img.shields.io/badge/release%20gate-failed-red)

</div>

ZONOS3-Mini (Zyphra) clones a voice from a short sample. A noisy sample is the common case, so I fine-tuned [RE-USE-Lite-Inworld](https://huggingface.co/Lucasgitguy-co/RE-USE-Lite-Inworld) to clean samples in a way that keeps the voice intact for ZONOS3-Mini's speaker encoder: the loss includes the distance between speaker embeddings of the cleaned and the clean sample, through the frozen ZONOS3-Mini encoder.

The release gate failed. ZONOS3-Mini's speaker embedding turned out to cope well with noise on its own, and cloning from the cleaned sample did not beat cloning from the noisy one on speaker similarity. The cleaner is much better for cloning than the general enhancer it started from, and on very noisy samples it lowers the word error rate of the clones. In webia it is an option, off by default.

Not affiliated with or endorsed by Zyphra, NVIDIA or Inworld.

## Results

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

Add `--clean` to run the cleaner on the sample first.

## Reproduce

`run.sh` holds every step. It expects about 20 GB free and an Apple silicon Mac; training takes about 3 hours on an M4.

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

Apache-2.0, see `LICENSE`. The cleaner weights derive from NVIDIA's RE-USE under OpenMDW-1.1 (`LICENSE-OpenMDW`). `NOTICE` lists every source. Copyright 2026 Lucas Van De Weerd.
