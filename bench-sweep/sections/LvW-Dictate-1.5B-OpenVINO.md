## Benchmark

KL divergence from the BF16 model ([LvW-Dictate-1.5B](https://huggingface.co/Lucasgitguy-co/LvW-Dictate-1.5B), commit `3c46930`, run in PyTorch) on the held-out text in its `calibration/heldout.txt`, measured the way llama-perplexity does for GGUF: 32 chunks of 512 tokens, second half of each scored (8,160 tokens). Lower is better. Same top token is how often the variant's most likely next token is BF16's. Speed: 128 new tokens, greedy, Apple M4 with 16 GB (MLX on the GPU, OpenVINO on the CPU).

| Variant | Mean KLD | 99th percentile | Same top token | tok/s |
|---|---:|---:|---:|---:|
| MLX 8bit | 0.0030 | 0.015 | 96.9% | 75.0 |
| MLX 4bit | 0.2803 | 1.640 | 72.3% | 125.1 |
| OpenVINO int8 (CPU) (this repo) | 0.0076 | 0.036 | 94.6% | 30.5 |
| OpenVINO int4 (CPU) (this repo) | 0.1377 | 0.806 | 80.7% | 21.0 |

Measured on 2026-12-08. For comparison, the [GGUF table](https://huggingface.co/Lucasgitguy-co/LvW-Dictate-1.5B-GGUF) measured on the same text with llama.cpp: Q4_K_M 0.1144 plain, 0.0221 dynamic. Script: [lm_kld.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).
