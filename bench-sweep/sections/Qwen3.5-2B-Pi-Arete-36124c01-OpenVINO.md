## Benchmark

KL divergence from the BF16 model ([Qwen3.5-2B-Pi-Arete-36124c01](https://huggingface.co/Lucasgitguy-co/Qwen3.5-2B-Pi-Arete-36124c01), commit `b76d26d`, run in PyTorch) on the held-out text in its `calibration/heldout.txt`, measured the way llama-perplexity does for GGUF: 32 chunks of 512 tokens, second half of each scored (8,160 tokens). Lower is better. Same top token is how often the variant's most likely next token is BF16's. Speed: 128 new tokens, greedy, Apple M4 with 16 GB (MLX on the GPU, OpenVINO on the CPU).

| Variant | Mean KLD | 99th percentile | Same top token | tok/s |
|---|---:|---:|---:|---:|
| MLX 4bit | 0.0877 | 0.412 | 83.2% | 84.7 |
| OpenVINO int8 (CPU) (this repo) | 0.0050 | 0.023 | 94.8% | 12.6 |
| OpenVINO int4 (CPU) (this repo) | 0.0701 | 0.421 | 86.1% | 12.5 |

Measured on 2026-12-08. For comparison, the [GGUF table](https://huggingface.co/Lucasgitguy-co/Qwen3.5-2B-Pi-Arete-36124c01-GGUF) measured on the same text with llama.cpp: Q4_K_M 0.0326 plain, 0.0145 dynamic. Script: [lm_kld.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).
