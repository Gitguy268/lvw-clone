## Benchmark

From `VERIFICATION.md` in this repo (1 November 2026); nothing was rerun. The included checkpoint is a synthetic smoke test, not a trained image-to-3D model: 12 procedural ellipsoid image/splat pairs (10 for training, 2 held out), 306,321 parameters, 100 AdamW steps on MPS.

| Held-out measure | Step 1 | Step 100 |
|---|---:|---:|
| Loss | 1.357 | 0.553 |
| Occupancy IoU | | 0.483 |

This only shows that the pipeline learns; no real images or teacher outputs were used, so there is no image-to-3D quality result to report. Collected into this card on 2026-12-08.
