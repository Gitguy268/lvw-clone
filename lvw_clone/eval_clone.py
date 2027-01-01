"""End-to-end clone eval on the held-out noisy-reference set.

Stage `clean`: runs each cleaner over the references (MPS) -> evalset/<set>/ref_<cond>/.
Stage `tts`:   ZONOS3-Mini (MLX server on 127.0.0.1:1919, speaker_mode=embedding, fixed seed) clones every
               condition -> evalset/<set>/gen_<cond>/.
Stage `score`: independent speaker similarity (microsoft/wavlm-base-plus-sv; never MECT, which the cleaner trained on)
               against the clean reference, WER with Whisper, gate -> results/<set>.json.

    python -m lvw_clone.eval_clone clean|tts|score [--model runs/r1/best]
"""
import argparse
import base64
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
CONDS = ["noisy", "inworld", "lvw", "clean", "clean_lvw"]


LIMIT = None  # --limit: first N items only (probes)
MODE = "embedding"  # ZONOS3 speaker_mode; generations go to gen_<mode>_<cond>/
TAG = "r1"  # cleaner tag; its cleaned references go to ref_<cond>_<tag>/
CONDS_RUN = CONDS
ENCODER = {"enc": "noisy", "clean_enc": "clean"}  # noise-robust speaker encoder (v2): condition -> references it hears


def ref_dir(es, cond):
    cond = ENCODER.get(cond, cond)
    return es / (f"ref_{cond}_{TAG}" if cond in ("lvw", "clean_lvw") else f"ref_{cond}")


def gen_dir(es, cond):
    return es / (f"gen_{MODE}_{cond}_{TAG}" if cond in ("lvw", "clean_lvw", *ENCODER) else f"gen_{MODE}_{cond}")


def items(es):
    return [json.loads(l) for l in open(es / "items.jsonl")][:LIMIT]


def chunked(fn, x, seconds=4.0, overlap=1.0):
    """fn over Hann-weighted overlapping windows (as RE-USE's inference_chunk.py); short clips in one go."""
    n, hop = int(seconds * SR), int((seconds - overlap) * SR)
    if len(x) <= n:
        return fn(x)
    out, wsum = np.zeros(len(x), np.float32), np.zeros(len(x), np.float32)
    win = np.hanning(n).astype(np.float32) + 1e-3
    for s0 in range(0, len(x), hop):
        seg = x[s0:s0 + n]
        y = fn(seg)
        w = win[:len(seg)]
        out[s0:s0 + len(seg)] += y * w
        wsum[s0:s0 + len(seg)] += w
        if s0 + n >= len(x):
            break
    return out / wsum


def stage_clean(es, model):
    import torch
    from reuse_lite.model import enhance, load_student
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    jobs = [("inworld", ROOT / "base", "ref_noisy"), ("lvw", Path(model), "ref_noisy"),
            ("clean_lvw", Path(model), "ref_clean")]
    for cond, path, src in jobs:
        net, cfg = load_student(str(path), dev)
        ref_dir(es, cond).mkdir(exist_ok=True)
        for it in items(es):
            dst = ref_dir(es, cond) / f"{it['id']}.wav"
            if dst.exists():
                continue
            x, sr = sf.read(es / src / f"{it['id']}.wav", dtype="float32")
            y = chunked(lambda w: enhance(net, cfg, torch.from_numpy(w)[None].to(dev), SR)[0].cpu().numpy(), x)
            if dev == "mps":
                torch.mps.empty_cache()  # MPS keeps every clip's scan buffers otherwise (ran out of RAM 2026-12-08)
            sf.write(dst.with_suffix(".tmp.wav"), y, SR, subtype="FLOAT")
            dst.with_suffix(".tmp.wav").rename(dst)
        print("cleaned", cond, flush=True)


def stage_embed(es, model):
    """Embeddings of the v2 encoder as .npy files, sent to the server instead of audio."""
    import torch
    from lvw_clone.mect import load_mect
    mect = load_mect("cpu")
    from safetensors.torch import load_file
    mect.model.load_state_dict(load_file(model), strict=True)
    for cond in ENCODER:
        out = es / f"emb_{cond}_{TAG}"
        out.mkdir(exist_ok=True)
        for it in items(es):
            x, _ = sf.read(ref_dir(es, cond) / f"{it['id']}.wav", dtype="float32")
            with torch.no_grad():
                np.save(out / f"{it['id']}.npy", mect(torch.from_numpy(x), SR)[0].numpy())
        print("embedded", cond, flush=True)


def wav_b64(path):
    import io
    x, sr = sf.read(path, dtype="float32")
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


def stage_tts(es, url):
    for cond in CONDS_RUN:
        out = gen_dir(es, cond)
        out.mkdir(exist_ok=True)
        for k, it in enumerate(items(es)):
            dst = out / f"{it['id']}.wav"
            if dst.exists():
                continue
            if cond in ENCODER:
                blob = (es / f"emb_{cond}_{TAG}" / f"{it['id']}.npy").read_bytes()
                voice = dict(speaker_embedding_base64=base64.b64encode(blob).decode(), speaker_embedding_name="v.npy")
            else:
                voice = dict(speaker_audio_base64=wav_b64(ref_dir(es, cond) / f"{it['id']}.wav"))
            body = dict(text=it["text"], language="en_us", seed=1000 + k, stream=False, format="wav", speaker_mode=MODE, **voice)
            req = urllib.request.Request(url + "/v2/generate", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:
                dst.with_suffix(".tmp").write_bytes(r.read())
            dst.with_suffix(".tmp").rename(dst)
        print("generated", cond, flush=True)


def norm(t):
    return re.sub(r"[^a-z0-9' ]", " ", t.lower()).split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


def bootstrap(a, b, n=5000, seed=0):
    """95% CI of mean(a - b) over paired items."""
    rng = np.random.default_rng(seed)
    d = np.asarray(a) - np.asarray(b)
    m = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(n)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def stage_score(es, name):
    import torch
    from scipy import signal
    from transformers import AutoFeatureExtractor, WavLMForXVector
    import mlx_whisper
    from speechmos import dnsmos

    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()

    def load16(p):
        x, sr = sf.read(p, dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        g = np.gcd(sr, SR)
        return signal.resample_poly(x, SR // g, sr // g).astype(np.float32) if sr != SR else x

    def emb(x):
        with torch.no_grad():
            e = sv(**fe(x, sampling_rate=SR, return_tensors="pt")).embeddings[0]
        return torch.nn.functional.normalize(e, dim=-1)

    from lvw_clone.mect import load_mect
    mect = load_mect("cpu")

    def mect_emb(x):
        with torch.no_grad():
            return torch.nn.functional.normalize(mect(torch.from_numpy(x), SR)[0], dim=-1)

    its = items(es)
    clean = {it["id"]: emb(load16(es / "ref_clean" / f"{it['id']}.wav")) for it in its}
    clean_m = {it["id"]: mect_emb(load16(es / "ref_clean" / f"{it['id']}.wav")) for it in its}
    res = {}
    empty = {}
    for cond in CONDS_RUN:
        sims, wers, refsim, refmect, mos = [], [], [], [], []
        for it in its:
            g = gen_dir(es, cond) / f"{it['id']}.wav"
            gx = load16(g)
            r = load16(ref_dir(es, cond) / f"{it['id']}.wav")
            refsim.append(float(emb(r) @ clean[it["id"]]))
            refmect.append(float(mect_emb(r) @ clean_m[it["id"]]))
            if len(gx) < SR // 10:  # TTS returned (almost) nothing: scored as a full failure, and counted
                empty.setdefault(cond, []).append(it["id"])
                sims.append(0.0); mos.append(1.0); wers.append(1.0)
                continue
            sims.append(float(emb(gx) @ clean[it["id"]]))
            mos.append(float(dnsmos.run(np.clip(gx, -1, 1), sr=SR)["ovrl_mos"]))
            hyp = mlx_whisper.transcribe(str(g), path_or_hf_repo="mlx-community/whisper-large-v3-turbo",
                                         language="en", temperature=0.0)["text"]
            wers.append(wer(it["text"], hyp))
        res[cond] = dict(sim=sims, wer=wers, dnsmos=mos, ref_sim=refsim, ref_mect=refmect)
        print(cond, "SIM", np.mean(sims).round(4), "WER", np.mean(wers).round(4), "DNSMOS", np.mean(mos).round(3), "refSIM", np.mean(refsim).round(4), "refMECT", np.mean(refmect).round(4))

    m = {c: {k: float(np.mean(v)) for k, v in r.items()} for c, r in res.items()}
    if set(CONDS) - set(res):
        print(json.dumps(m, indent=2))
        (ROOT / "results/parts").mkdir(parents=True, exist_ok=True)
        for c in res:
            (ROOT / "results/parts" / f"{name}-{c}.json").write_text(json.dumps(dict(ids=[i["id"] for i in its], empty=empty.get(c, []), **res[c])))
        return
    gate = {
        "G1_sim_gt_noisy": m["lvw"]["sim"] > m["noisy"]["sim"],
        "G1_sim_ge_inworld": m["lvw"]["sim"] >= m["inworld"]["sim"],
        "G2_wer_le_noisy_plus_1pt": m["lvw"]["wer"] <= m["noisy"]["wer"] + 0.01,
        "G3_no_harm": m["clean_lvw"]["sim"] >= 0.98 * m["clean"]["sim"],
    }
    out = dict(set=name, n=len(its), speakers=len({i["speaker"] for i in its}), means=m, gate=gate,
               ci_sim_lvw_minus_noisy=bootstrap(res["lvw"]["sim"], res["noisy"]["sim"]),
               ci_sim_lvw_minus_inworld=bootstrap(res["lvw"]["sim"], res["inworld"]["sim"]),
               empty_outputs=empty, per_item={c: r for c, r in res.items()}, ids=[i["id"] for i in its])
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(dict(means=m, gate=gate, ci_noisy=out["ci_sim_lvw_minus_noisy"],
                          ci_inworld=out["ci_sim_lvw_minus_inworld"]), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["clean", "embed", "tts", "score"])
    ap.add_argument("--set", default="libritts-musan")
    ap.add_argument("--model", default=str(ROOT / "runs/r1/best"))
    ap.add_argument("--url", default="http://127.0.0.1:1919")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mode", default="embedding", choices=["embedding", "reference"])
    ap.add_argument("--tag", default="r1", help="names the cleaner's folders; change it with --model")
    ap.add_argument("--conds", default=",".join(CONDS))
    a = ap.parse_args()
    global LIMIT, CONDS_RUN, MODE, TAG
    LIMIT, CONDS_RUN, MODE, TAG = a.limit, a.conds.split(","), a.mode, a.tag
    es = ROOT / "evalset" / a.set
    {"clean": lambda: stage_clean(es, a.model), "embed": lambda: stage_embed(es, a.model), "tts": lambda: stage_tts(es, a.url),
     "score": lambda: stage_score(es, f"{a.set}-{a.mode}-{a.tag}")}[a.stage]()


if __name__ == "__main__":
    main()
