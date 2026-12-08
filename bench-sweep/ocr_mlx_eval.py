"""Score an Ultimate-OCR MLX repo on the same rows and metric that its project used for the OpenVINO builds.

usage: ocr_mlx_eval.py PROJECT_DIR MLX_REPO BF16_RUN_DIR [autocorrect]   (hf-calibrate venv: mlx-vlm)
Rows, prompt, image preparation, token budget and scoring come from PROJECT_DIR/training.py and mirage_ocr.py
(Ultimate-ocr-v4): CER on 200 IAM test lines and the 200 FUNSD test fields; for Autocorrect chrF on 100 GNHK test
blocks against the corrected references, and FUNSD CER. Greedy decoding. Prints one JSON line.
"""
import json, sys, time
from pathlib import Path

proj, repo, bf16 = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
autocorrect = sys.argv[4:] == ["autocorrect"]
sys.path.insert(0, str(proj))
import training as t  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402
from mlx_vlm import generate, load  # noqa: E402

if autocorrect:
    from sacrebleu.metrics import CHRF
    corrected = json.loads((bf16 / "references.json").read_text())
    _, blocks = t.gnhk("test")
    blocks = t.sample(t.sample(blocks, t.BLOCK_TEST, "blocks"), 100, "quant")
    sets = {"gnhk_blocks_100": [(k, corrected[k], img) for k, _, img in blocks], "funsd_test_200": t.examples("test", 4)}
    def score(rows, out):
        if rows[0][0].startswith("gnhk/"):
            hyp = [" ".join(out[k].split()) for k, _, _ in rows]
            return {"units": len(rows), "chrf": CHRF().corpus_score(hyp, [[" ".join(r.split()) for _, r, _ in rows]]).score}
        return t.metrics(rows, out)
else:
    sets = {"iam_200": t.sample(t.sample(t.iam_lines("test"), t.IAM_TEST, "iam"), 200, "quant"), "funsd_test_200": t.examples("test", 4)}
    score = t.metrics

model, processor = load(repo)
report = {"variant": repo, "commit": HfApi().model_info(repo).sha, "runtime": "mlx-vlm (Apple M4 GPU)"}
for name, rows in sets.items():
    started, out = time.time(), {}
    for key, _, image in rows:
        img = t.prepare_image(t.as_image(image))
        r = generate(model, processor, t.raw_prompt(t.PROMPTS["text"]), image=[img], max_tokens=t.tokens_for(key),
                     temperature=0.0, verbose=False)
        out[key] = (r.text if hasattr(r, "text") else r).strip()
    report[name] = {**score(rows, out), "seconds": round(time.time() - started)}
    print(name, report[name], file=sys.stderr, flush=True)
print(json.dumps(report))
