---
license: apache-2.0
base_model: Lucasgitguy-co/LvW-Clone
pipeline_tag: audio-to-audio
tags:
- gguf
- audio.cpp
- speech-enhancement
- voice-cloning
- webgpu
---

# LvW-Clone cleaner GGUF

GGUF copies of the [LvW-Clone](https://huggingface.co/Lucasgitguy-co/LvW-Clone) cleaner for [audio.cpp](https://github.com/0xShug0/audio.cpp). [webia](https://github.com/Gitguy268/webia) uses the f16 file in the browser (WebAssembly and WebGPU) in front of ZONOS3-Mini's voice cloning.

Release gate: FAILED. Cloning from the cleaned sample did not beat cloning from the noisy sample on speaker similarity. The main card has every score and what they mean.

Not affiliated with or endorsed by Zyphra, NVIDIA or Inworld.

| File | Size | Against PyTorch (min / mean) |
| --- | ---: | --- |
| `lvw-clone-cleaner-f32.gguf` | 9.1 MiB | 65.9 / 74.5 dB |
| `lvw-clone-cleaner-f16.gguf` | 4.8 MiB | 63.5 / 64.4 dB |

audio.cpp loads 4-block RE-USE models with `audiocpp-reuse-depth.patch` from [re-use-lite](https://github.com/Gitguy268/re-use-lite), on commit a6e32214e762aca6126eb7206a5497f11d064303.

```sh
audiocpp_cli --task s2s --family reuse --model lvw-clone-cleaner-f16.gguf --backend cpu \
  --audio noisy-sample.wav --out cleaned.wav
```

In Chromium with WebGPU on an Apple M4 the f16 file cleaned 3 to 11 s samples in 1.3 to 4.4 s, 28 to 46 dB from the PyTorch output.

Apache-2.0. The weights derive from NVIDIA's RE-USE (OpenMDW-1.1, copy in `LICENSE-OpenMDW`); see `NOTICE`. Copyright 2026 Lucas Van De Weerd.
