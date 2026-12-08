## Benchmark

KL divergence from the BF16 model ([K2-Horizon-0.9B-System1](https://huggingface.co/Lucasgitguy-co/K2-Horizon-0.9B-System1), commit `ad93c2b`, run in PyTorch) on the held-out text in its `calibration/heldout.txt`, measured the way llama-perplexity does for GGUF: 32 chunks of 512 tokens, second half of each scored (8,160 tokens). Lower is better. Same top token is how often the variant's most likely next token is BF16's. Speed: 128 new tokens, greedy, Apple M4 with 16 GB (MLX on the GPU, OpenVINO on the CPU).

| Variant | Mean KLD | 99th percentile | Same top token | tok/s |
|---|---:|---:|---:|---:|
| MLX 8bit | 0.0020 | 0.012 | 98.1% | 84.9 |
| MLX 4bit | 0.1586 | 1.142 | 82.5% | 133.4 |
| OpenVINO int8 (CPU) (this repo) | 0.0049 | 0.027 | 96.0% | 20.8 |
| OpenVINO int4 (CPU) (this repo) | 0.0929 | 0.726 | 86.1% | 17.4 |

Measured on 2026-12-08. For comparison, the [GGUF table](https://huggingface.co/Lucasgitguy-co/K2-Horizon-0.9B-System1-GGUF) measured on the same text with llama.cpp: Q4_K_M 0.0802 plain, 0.0161 dynamic. Script: [lm_kld.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).
