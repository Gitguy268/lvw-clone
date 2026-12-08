## Benchmark

KL divergence from the BF16 model ([wiki-model](https://huggingface.co/Lucasgitguy-co/wiki-model), commit `e3419ae`, run in PyTorch) on the held-out text in its `calibration/heldout.txt`, measured the way llama-perplexity does for GGUF: 32 chunks of 512 tokens, second half of each scored (8,160 tokens). Lower is better. Same top token is how often the variant's most likely next token is BF16's. Speed: 128 new tokens, greedy, Apple M4 with 16 GB (MLX on the GPU, OpenVINO on the CPU).

| Variant | Mean KLD | 99th percentile | Same top token | tok/s |
|---|---:|---:|---:|---:|
| MLX 8bit | 0.0041 | 0.021 | 96.6% | 302.6 |
| MLX 4bit (this repo) | 0.4040 | 1.754 | 67.7% | 329.8 |
| OpenVINO int8 (CPU) | 0.0060 | 0.033 | 95.3% | 118.1 |

The MLX configs were missing a top-level `rope_theta`, so mlx-lm used 10,000 instead of 100,000 and every MLX answer drifted (KLD 0.109 even for 8-bit); that was fixed in both MLX repos on 2026-12-08 and the numbers are for the fixed files. The 4-bit file loses a lot on a model this small (135M parameters). Measured on 2026-12-08. For comparison, the [GGUF table](https://huggingface.co/Lucasgitguy-co/wiki-model-GGUF) measured on the same text with llama.cpp: Q4_K_M 0.0509 plain, 0.0154 dynamic. Script: [lm_kld.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).
