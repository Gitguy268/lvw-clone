## Benchmark

KL divergence from the BF16 model ([MiniCPM5-2B-Pi-Arete-f04bd1bc](https://huggingface.co/Lucasgitguy-co/MiniCPM5-2B-Pi-Arete-f04bd1bc), commit `5f1df22`, run in PyTorch) on the held-out text in its `calibration/heldout.txt`, measured the way llama-perplexity does for GGUF: 32 chunks of 512 tokens, second half of each scored (8,160 tokens). Lower is better. Same top token is how often the variant's most likely next token is BF16's. Speed: 128 new tokens, greedy, Apple M4 with 16 GB (MLX on the GPU, OpenVINO on the CPU).

| Variant | Mean KLD | 99th percentile | Same top token | tok/s |
|---|---:|---:|---:|---:|
| MLX 4bit | 0.1538 | 0.878 | 77.8% | 72.9 |
| OpenVINO int8 (CPU) (this repo) | 0.0056 | 0.028 | 94.6% | 13.4 |
| OpenVINO int4 (CPU) (this repo) | 0.1149 | 0.726 | 81.4% | 13.7 |

Measured on 2026-12-08. For comparison, the [GGUF table](https://huggingface.co/Lucasgitguy-co/MiniCPM5-2B-Pi-Arete-f04bd1bc-GGUF) measured on the same text with llama.cpp: Q4_K_M 0.0548 plain, 0.0373 dynamic. Script: [lm_kld.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).
