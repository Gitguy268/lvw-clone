"""Write the '## Benchmark' section for every MLX/OpenVINO variant of one family from results/lm.jsonl.

usage: lm_sections.py BASE_NAME [note]   -> sections/<variant repo>.md (one per repo)
"""
import json, re, sys, urllib.request
base, note = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
rows = [json.loads(l) for l in open("results/lm.jsonl")]
rows = [r for r in rows if r["base"] == f"Lucasgitguy-co/{base}"]
meta = json.load(open(f"work/{base}/meta.json"))


def label(r):
    v = r["variant"].split("/", 1)[1]
    if "OpenVINO" in v:
        return f"OpenVINO {v.rsplit('/', 1)[1]} (CPU)", v.split("/")[0]
    return f"MLX {v.rsplit('-', 1)[1]}", v


def gguf_context():
    try:
        t = urllib.request.urlopen(f"https://huggingface.co/Lucasgitguy-co/{base}-GGUF/raw/main/README.md", timeout=30).read().decode()
    except Exception:
        return ""
    m = re.search(r"\| `[^`]*dyn-Q4_K_M\.gguf` \| [\d.]+ \| ([\d.]+) \| [\d.]+ \| ([\d.]+) \|", t)
    q8 = re.search(r"\| `[^`]*Q8_0[^`]*\.gguf` \| [\d.]+ \| ([\d.]+) \|", t)
    if not m:
        return ""
    return (f" For comparison, the [GGUF table](https://huggingface.co/Lucasgitguy-co/{base}-GGUF) measured on the same text"
            f" with llama.cpp: Q4_K_M {float(m.group(2)):.4f} plain, {float(m.group(1)):.4f} dynamic.")


ctx = gguf_context()
repos = sorted({label(r)[1] for r in rows})
for repo in repos:
    lines = ["## Benchmark", "",
             f"KL divergence from the BF16 model ([{base}](https://huggingface.co/Lucasgitguy-co/{base}), commit `{meta['commit'][:7]}`, run in PyTorch) "
             f"on the held-out text in its `calibration/heldout.txt`, measured the way llama-perplexity does for GGUF: "
             f"{rows[0]['chunks']} chunks of 512 tokens, second half of each scored ({rows[0]['scored_tokens']:,} tokens). "
             "Lower is better. Same top token is how often the variant's most likely next token is BF16's. "
             "Speed: 128 new tokens, greedy, Apple M4 with 16 GB (MLX on the GPU, OpenVINO on the CPU).", "",
             "| Variant | Mean KLD | 99th percentile | Same top token | tok/s |", "|---|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: (("OpenVINO" in r["variant"]), r["kld_mean"])):
        lab, rr = label(r)
        here = " (this repo)" if rr == repo else ""
        lines.append(f"| {lab}{here} | {r['kld_mean']:.4f} | {r['kld_p99']:.3f} | {100 * r['same_top1']:.1f}% | {r['tok_s']} |")
    lines += ["", (note + " " if note else "") + f"Measured on 2026-12-08.{ctx} Script: [lm_kld.py](https://github.com/Gitguy268/lvw-clone/tree/main/bench-sweep).", ""]
    open(f"sections/{repo}.md", "w").write("\n".join(lines))
    print(repo)
