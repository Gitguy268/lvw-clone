## Benchmark

Scored on 2026-12-08 with mlx-vlm on an Apple M4 (16 GB), greedy decoding, with the rows and metrics from [ultimate-ocr-v4](https://github.com/Gitguy268/ultimate-ocr-v4) that the OpenVINO build was scored on: chrF against the corrected references on 100 GNHK test blocks (higher is better), and CER on 200 FUNSD test fields, which should be read without changes (lower is better).

| Test set | This repo (MLX) | PyTorch BF16 | OpenVINO int4 | Seconds on M4 |
|---|---:|---:|---:|---:|
| GNHK, 100 blocks, chrF | 84.5 | 85.0 | 82.8 | 111 |
| FUNSD, 200 fields, CER | 3.20% | 3.34% | 3.53% | 41 |

Script: [ocr_mlx_eval.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep), MLX repo commit `3a9e149`.
