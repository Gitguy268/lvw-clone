## Benchmark

From the evaluation files already in this repo (`baseline.json`, `quantized-baseline.json`, `finetuned.json`), measured when the adapter was trained: 100 examples of the CORD v2 test split, resized and length-filtered, so not the official CORD benchmark. Leaf micro F1 compares every JSON path and value exactly (menu order counts).

| Model | Valid JSON | Exact JSON match | Leaf micro F1 |
|---|---:|---:|---:|
| Xiaomi-OCR-0 | 66% | 0% | 0.040 |
| Xiaomi-OCR-0, quantized | 67% | 0% | 0.002 |
| Xiaomi-OCR-0 + this adapter | 59% | 9% | 0.294 |

The adapter makes far more fields come out right, but slightly fewer answers parse as JSON. Collected into this card on 2026-12-08; nothing was rerun.
