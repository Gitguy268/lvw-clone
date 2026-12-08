"""PyTorch (BF16) CER of each model column in Ultimate-ocr-v4's saved predictions.json, on the rows ocr_mlx_eval.py uses."""
import json, sys
sys.path.insert(0, "/Volumes/SDrive/Ultimate-ocr-v4")
import training as t
pred = json.load(open("/Volumes/SDrive/Ultimate-ocr-v4/runs/8c24f6d2d63728b6f371/Ultimate-OCR-4/predictions.json"))
sets = {"iam_200": t.sample(t.sample(t.iam_lines("test"), t.IAM_TEST, "iam"), 200, "quant"), "funsd_test_200": t.examples("test", 4)}
by = {r["id"]: r for r in pred}
out = {}
for col in ("ultimate-ocr-v3", "ultimate-ocr-4"):
    out[col] = {}
    for name, rows in sets.items():
        missing = [k for k, _, _ in rows if k not in by]
        out[col][name] = {"missing": len(missing)} if missing else t.metrics(rows, {k: by[k][col] for k, _, _ in rows})
json.dump(out, open("results/ocr-bf16-refs.json", "w"), indent=1)
print(json.dumps({c: {n: round(v.get("cer", -1), 4) for n, v in d.items()} for c, d in out.items()}))
