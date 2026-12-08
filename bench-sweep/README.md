# Benchmark sweep

Benchmarks for every model of mine on Hugging Face and GitHub that had no measured result on its card (2026-12-08). `ledger.json` lists every repo, its status, the method and a link to the card commit that added the numbers.

| Kind | Method | Script |
|---|---|---|
| Lossless GGUF/MLX containers | every tensor compared with the original checkpoint, so the base card's results apply | `verify_container.py`, `verify_pair.py` |
| MLX and OpenVINO quants of language models | KL divergence from the BF16 model on the repo's `calibration/heldout.txt`, 32 × 512 tokens, second half scored (as llama-perplexity does for the GGUF tables); same top token; tok/s on an M4 | `lm_kld.py`, `lm_queue.sh` |
| Task variants and bases without numbers | the base card's own metric on a fixed subset | per family, see `ledger.json` |
| Results already in the repo but not on the card | copied onto the card, nothing rerun | `sections/` |

`card.py` adds or replaces a `## Benchmark` section in a card and uploads it against the commit it read, so nothing else on the card changes. Raw results are in `results/`.
