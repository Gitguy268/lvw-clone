## Benchmark

From `runs/decoder-pilot-01/metrics.json` in this repo: 32 held-out synthetic RGBA layers (256 × 256), the same images and deterministic posterior modes for both decoders. Mean absolute error, lower is better.

| Decoder | Alpha | Edge-weighted alpha | Composite RGB |
|---|---:|---:|---:|
| Ming-Image-0.2-Design-Layer | 0.00420 | 0.0302 | 0.00399 |
| Layars-1 | 0.00231 | 0.0262 | 0.00261 |

All three errors went down (alpha by 45%), so the run counts as improved under its own rule. This covers decoder reconstruction on synthetic graphics only, not full layer decomposition. Collected into this card on 2026-12-08; nothing was rerun.
