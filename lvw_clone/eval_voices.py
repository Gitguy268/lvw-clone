"""Compare ways to turn a noisy sample into a ZONOS3-Mini speaker embedding, with several clones per voice.

One clone per voice is too noisy a measure (one failed clone moved the v2 gate by 0.01), so every voice gets several seeds and
intervals resample speakers, not clips.

    python -m lvw_clone.eval_voices embed SET                    embeddings of every condition (needs ref_reuse, see clean_refs)
    python -m lvw_clone.eval_voices tts SET --conds a,b          clones, ZONOS3-Mini MLX server on port 1919
    python -m lvw_clone.eval_voices score SET --conds a,b [--wer]
"""
import argparse
import base64
import io
import json
import urllib.error
import urllib.request

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import signal

from .eval_clone import ROOT, SR, wer

DEV = "mps" if torch.backends.mps.is_available() else "cuda"


def _empty():
    buf = io.BytesIO()
    sf.write(buf, np.zeros(0, np.float32), 44100, format="WAV", subtype="PCM_16")
    return buf.getvalue()


EMPTY = _empty()  # scored as a complete failure


def fuse(*e):
    """Mean direction of several embeddings, with the mean of their lengths."""
    return F.normalize(sum(F.normalize(x, dim=-1) for x in e), dim=-1) * sum(x.norm(dim=-1, keepdim=True) for x in e) / len(e)


def embed(es, items, model, tag):
    from safetensors.torch import load_file
    from .mect import load_mect
    old, new, half = load_mect(DEV), load_mect(DEV), load_mect(DEV)
    new.model.load_state_dict(load_file(model) if model.endswith(".safetensors") else torch.load(model, map_location="cpu", weights_only=True)["average"], strict=True)
    with torch.no_grad():  # halfway between the two sets of weights
        for h, n in zip(half.parameters(), new.parameters()):
            h.lerp_(n, .5)
    e = {}
    with torch.no_grad():
        for it in items:
            for ref in ("noisy", "reuse", "clean"):
                x = torch.from_numpy(sf.read(es / f"ref_{ref}/{it['id']}.wav", dtype="float32")[0])
                for name, m in (("old", old), ("new", new), ("half", half)):
                    e.setdefault(f"{name}-{ref}", []).append(m(x, SR)[0].cpu())
    e = {k: torch.stack(v) for k, v in e.items()}
    e["fuse"] = fuse(e["new-noisy"], e["new-reuse"])
    e["fuse-old"] = fuse(e["new-noisy"], e["old-reuse"])
    e["pair"] = fuse(e["old-noisy"], e["new-noisy"])
    e["trio"] = fuse(e["old-noisy"], e["new-noisy"], e["old-reuse"])
    e["half-fuse"] = fuse(e["half-noisy"], e["old-reuse"])
    with torch.no_grad():
        for name, ref in (("old-v1", "lvw_r2"), ("old-clean-reuse", "clean_reuse")):  # the v1 cleaner, and the no-harm check
            if (es / f"ref_{ref}").is_dir():
                e[name] = torch.stack([old(torch.from_numpy(sf.read(es / f"ref_{ref}/{it['id']}.wav", dtype="float32")[0]), SR)[0].cpu() for it in items])
    if "old-clean-reuse" in e:
        e["fuse-old-clean"] = fuse(e["new-clean"], e["old-clean-reuse"])
    clean = e["old-clean"]
    if tag:  # another trained encoder next to the first: only what depends on it
        e = {f"{k}@{tag}": v for k, v in e.items() if k.startswith(("new", "half", "fuse"))}
    torch.save({**(torch.load(es / "voices.pt", weights_only=True) if tag else {}), **e}, es / "voices.pt")
    for k, v in e.items():
        print(f"{k:12} cosine to clean {F.cosine_similarity(v, clean).mean():.3f}", flush=True)


def tts(es, items, conds, seeds):
    """Four requests at a time, the server's default number of slots."""
    from concurrent.futures import ThreadPoolExecutor
    e = torch.load(es / "voices.pt", weights_only=True)

    def clone(job):
        c, s, k, dst = job
        buf = io.BytesIO()
        np.save(buf, e[c][k].numpy())
        body = dict(text=items[k]["text"], language="en_us", seed=20000 + 1000 * s + k, stream=False, format="wav", speaker_mode="embedding",
                    speaker_embedding_base64=base64.b64encode(buf.getvalue()).decode(), speaker_embedding_name="v.npy")
        req = urllib.request.Request("http://127.0.0.1:1919/v2/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    wav = r.read()
                break
            except urllib.error.HTTPError as err:  # the C++ server answers 500 where the MLX server returns an empty clip
                print("server error", err.code, c, s, items[k]["id"], "attempt", attempt + 1, flush=True)
                if err.code != 500:
                    raise
                wav = EMPTY
        dst.with_suffix(".tmp").write_bytes(wav)
        dst.with_suffix(".tmp").rename(dst)

    jobs = []
    for c in conds:
        for s in range(seeds):
            (es / "voices" / c / str(s)).mkdir(parents=True, exist_ok=True)
            jobs += [(c, s, k, es / "voices" / c / str(s) / f"{it['id']}.wav") for k, it in enumerate(items)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(clone, [j for j in jobs if not j[3].exists()]))
    print("cloned", *conds, flush=True)


def transcriber():
    """Whisper large-v3-turbo: the MLX port on a Mac, OpenAI's own code elsewhere."""
    if DEV == "mps":
        import mlx_whisper
        return lambda p: mlx_whisper.transcribe(p, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en", temperature=0.0)["text"]
    import whisper
    m = whisper.load_model("turbo", device=DEV)
    return lambda p: m.transcribe(p, language="en", temperature=0.0)["text"]


def score(es, items, conds, seeds, words):
    from transformers import AutoFeatureExtractor, WavLMForXVector
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval().to(DEV)

    hear = transcriber() if words else None

    def load(p):
        x, sr = sf.read(p, dtype="float32")
        x = x.mean(1) if x.ndim > 1 else x
        g = np.gcd(sr, SR)
        return signal.resample_poly(x, SR // g, sr // g).astype(np.float32) if sr != SR else x

    def voice(x):
        with torch.no_grad():
            return F.normalize(sv(**fe(x, sampling_rate=SR, return_tensors="pt").to(DEV)).embeddings[0], dim=-1).cpu()

    clean = [voice(load(es / f"ref_clean/{it['id']}.wav")) for it in items]
    (es / "scores").mkdir(exist_ok=True)
    for c in conds:
        r = dict(sim=[], **(dict(wer=[], dnsmos=[]) if words else {}))
        for s in range(seeds):
            row = {k: [] for k in r}
            for it, ref in zip(items, clean):
                p = es / "voices" / c / str(s) / f"{it['id']}.wav"
                x = load(p)
                empty = len(x) < SR // 10  # an empty clone is a complete failure
                row["sim"].append(0.0 if empty else float(voice(x) @ ref))
                if words:
                    from speechmos import dnsmos
                    row["wer"].append(1.0 if empty else float(wer(it["text"], hear(str(p)))))
                    row["dnsmos"].append(1.0 if empty else float(dnsmos.run(np.clip(x, -1, 1), sr=SR)["ovrl_mos"]))
            for k in r:
                r[k].append(row[k])
        (es / "scores" / f"{c}.json").write_text(json.dumps(r))
        print(f"{c:12}", {k: round(float(np.mean(v)), 4) for k, v in r.items()}, "empty", int((np.array(r["sim"]) == 0).sum()), flush=True)


def interval(a, b, speakers, n=5000):
    """95% interval of mean(a - b), resampling speakers. a, b: seeds x clips."""
    d, rng = (np.array(a) - np.array(b)).mean(0), np.random.default_rng(0)
    groups = [d[[i for i, s in enumerate(speakers) if s == q]] for q in sorted(set(speakers))]
    m = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean() for _ in range(n)]
    return [round(float(v), 4) for v in (d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["embed", "tts", "score"])
    ap.add_argument("set")
    ap.add_argument("--conds", default="old-noisy,new-noisy,old-reuse,fuse,fuse-old,old-clean")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--model", default=str(ROOT / "out/encoder/model.safetensors"))
    ap.add_argument("--tag", default="", help="embed: add this model's conditions as <condition>@<tag>")
    ap.add_argument("--wer", action="store_true")
    a = ap.parse_args()
    es = ROOT / "evalset" / a.set
    items, conds = [json.loads(l) for l in open(es / "items.jsonl")], a.conds.split(",")
    if a.stage == "embed":
        embed(es, items, a.model, a.tag)
    elif a.stage == "tts":
        tts(es, items, conds, a.seeds)
    else:
        score(es, items, conds, a.seeds, a.wer)


if __name__ == "__main__":
    main()
