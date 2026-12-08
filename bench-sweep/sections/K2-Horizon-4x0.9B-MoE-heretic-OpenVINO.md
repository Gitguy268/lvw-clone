## Benchmark

KL divergence from the BF16 model ([K2-Horizon-4x0.9B-MoE-heretic](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-heretic), commit `0e07c21`, run in PyTorch) on the held-out text in its `calibration/heldout.txt`, measured the way llama-perplexity does for GGUF: 32 chunks of 512 tokens, second half of each scored (8,160 tokens). Lower is better. Same top token is how often the variant's most likely next token is BF16's. Speed: 128 new tokens, greedy, Apple M4 with 16 GB (MLX on the GPU, OpenVINO on the CPU).

| Variant | Mean KLD | 99th percentile | Same top token | tok/s |
|---|---:|---:|---:|---:|
| MLX 8bit | 0.0025 | 0.015 | 97.4% | 79.4 |
| MLX 4bit | 0.1599 | 0.933 | 81.4% | 132.8 |
| OpenVINO int8 (CPU) (this repo) | 0.0059 | 0.029 | 95.4% | 4.4 |
| OpenVINO int4 (CPU) (this repo) | 0.1037 | 0.701 | 84.8% | 4.4 |

Measured on 2026-12-08. For comparison, the [GGUF table](https://huggingface.co/Lucasgitguy-co/K2-Horizon-4x0.9B-MoE-heretic-GGUF) measured on the same text with llama.cpp: Q4_K_M 0.0989 plain, 0.0214 dynamic. Script: [lm_kld.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).
