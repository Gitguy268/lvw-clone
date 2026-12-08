## Benchmark

Checked on 2026-12-08: all three weight files are byte-identical to their pinned sources (SHA-256 of this repo's files = `provenance.json` = the upstream repos at the pinned revisions: `unsloth/Qwen-Image-2.1-Turbo-GGUF@5d1f9f7`, `webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF@accbcad`). Nothing here was trained or re-quantized, so image quality is that of those files. An image-quality score (for example CLIP score over a prompt set) was not measured for this package; `smoke-test.json` records only that a 512 × 512 image was generated.
