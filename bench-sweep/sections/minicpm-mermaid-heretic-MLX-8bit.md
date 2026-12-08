## Benchmark

KL divergence from the BF16 model ([minicpm-mermaid-heretic](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic), commit `285e17a`, run in PyTorch) on the held-out text in its `calibration/heldout.txt`, measured the way llama-perplexity does for GGUF: 32 chunks of 512 tokens, second half of each scored (8,160 tokens). Lower is better. Same top token is how often the variant's most likely next token is BF16's. Speed: 128 new tokens, greedy, Apple M4 with 16 GB (MLX on the GPU, OpenVINO on the CPU).

| Variant | Mean KLD | 99th percentile | Same top token | tok/s |
|---|---:|---:|---:|---:|
| MLX 8bit (this repo) | 0.0017 | 0.011 | 97.6% | 76.4 |
| MLX 4bit | 0.1083 | 0.765 | 84.4% | 86.0 |

Text only, through the language model (mlx-vlm); how well it reads diagrams in images was not measured here. Measured on 2026-12-08. For comparison, the [GGUF table](https://huggingface.co/Lucasgitguy-co/minicpm-mermaid-heretic-GGUF) measured on the same text with llama.cpp: Q4_K_M 0.0961 plain, 0.0451 dynamic. Script: [lm_kld.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).
