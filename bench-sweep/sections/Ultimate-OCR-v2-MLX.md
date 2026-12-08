## Benchmark

Scored on 2026-12-08 with mlx-vlm on an Apple M4 (16 GB), greedy decoding, using the rows, prompt, image preparation and character error rate (CER) from [ultimate-ocr-v4](https://github.com/Gitguy268/ultimate-ocr-v4)'s `training.py`: 200 IAM test lines (handwriting) and 200 FUNSD test fields, four per test page (printed forms). Lower CER is better. The PyTorch column is the original BF16 model on the same rows.

| Test set | This repo (MLX) | PyTorch BF16 | Exact match (MLX) | Seconds on M4 |
|---|---:|---:|---:|---:|
| IAM, 200 lines | 3.80% | not measured | 45.5% | 78 |
| FUNSD, 200 fields | 3.79% | 3.79% (main card, same 200 fields) | 74.5% | 41 |

Script: [ocr_mlx_eval.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep), MLX repo commit `3d41327`.
