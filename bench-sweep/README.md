# Benchmark sweep

Benchmarks for every model of mine on Hugging Face and GitHub that had no measured result on its card (2026-12-08). `ledger.json` lists every repo, its status, the method and a link to the card commit that added the numbers.

| Kind | Method | Script |
|---|---|---|
| Lossless GGUF/MLX containers | every tensor compared with the original checkpoint, so the base card's results apply | `verify_container.py`, `verify_pair.py` |
| MLX and OpenVINO quants of language models | KL divergence from the BF16 model on the repo's `calibration/heldout.txt`, 32 × 512 tokens, second half scored (as llama-perplexity does for the GGUF tables); same top token; tok/s on an M4 | `lm_kld.py`, `lm_queue.sh` |
| Ultimate-OCR MLX builds | CER on the same 200 IAM lines and 200 FUNSD fields the project scored its OpenVINO builds on (chrF on 100 GNHK blocks for Autocorrect), next to PyTorch BF16 on the same rows | `ocr_mlx_eval.py`, `ocr_refs.py`, `ov_int8_eval.py` |
| Vision-language models (minicpm-mermaid) | text-only KLD through the language model with mlx-vlm | `lm_kld.py` |
| Bases without a measured result | the repo's own verification record (image3d-student), or a byte-identity check against the pinned upstream files (Lucas-Image) | `sections/` |
| Results already in the repo but not on the card | copied onto the card, nothing rerun | `sections/` |

`card.py` adds or replaces a `## Benchmark` section in a card and uploads it against the commit it read, so nothing else on the card changes. Raw results are in `results/`.

## What came out

- MLX 8-bit and OpenVINO int8 builds stay close to BF16 in every language model family (mean KLD 0.0014 to 0.0076). The 4-bit builds lose much more (0.07 to 0.40); the GGUF dynamic Q4_K_M on the same text is better than MLX 4-bit in every family that has one.
- The wiki-model MLX configs lacked a top-level `rope_theta`, so mlx-lm ran the wrong RoPE base (KLD 0.109 even at 8-bit). The config was fixed in both MLX repos.
- I checked all 39 MLX repos for the same config problem. The 28 with a model config of their own were checked, and only the four minicpm-mermaid repos have no top-level `rope_theta`. They load through mlx-vlm, which reads the nested value (8-bit KLD 0.0014 to 0.0017), so they are fine. The other 11 are adapters, heads or tensor containers that use their base model's config.
- The Ultimate-OCR MLX builds (BF16) are within about 0.1 point of CER of PyTorch on the same rows (largest gap 0.11, v3 on FUNSD).
- No trained model exists only on GitHub: yue2-post and lvw-stt never produced weights, and the other model repos are already on Hugging Face.
- Not measured: image quality of Lucas-Image-2.1-Turbo (building stable-diffusion.cpp was not permitted in this session), and image-to-3D quality of image3d-student (its checkpoint is a synthetic smoke test).
