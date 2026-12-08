## Benchmark

From `evaluation.json` in this repo: the 119-example validation split of [mermaid-diagram-text-images](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-diagram-text-images) (revision `21bd677`), image to Mermaid, scored on the reference Mermaid text. Training ran a fixed 450 steps, so no checkpoint was picked on this split.

| Model | Loss | Perplexity | Token accuracy |
|---|---:|---:|---:|
| Qwen3.5-2B 4-bit (MLX) | 0.530 | 1.700 | 86.2% |
| + this adapter | 0.486 | 1.627 | 87.3% |

This measures how well the model predicts the reference text, not whether its diagrams parse or mean the same thing. Collected into this card on 2026-12-08; nothing was rerun.
