"""Held-out noisy-reference set: LibriTTS-R test-clean speakers (never in training) + MUSAN noise at 0-10 dB SNR.

Per speaker: 2 reference clips (3-12 s) and, for each, a target sentence taken from another utterance of the same
speaker. Writes evalset/<name>/{ref_clean,ref_noisy}/<id>.wav (16 kHz) and items.jsonl.

    python -m lvw_clone.evalset [--speakers 24] [--per 2]
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "evalset/src"
SR = 16000


def load16(b):
    x, sr = sf.read(io.BytesIO(b), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    g = np.gcd(sr, SR)
    return signal.resample_poly(x, SR // g, sr // g).astype(np.float32)


def mix(clean, noise, snr, rng):
    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / len(noise))))
    s0 = int(rng.integers(0, len(noise) - len(clean) + 1))
    n = noise[s0:s0 + len(clean)]
    ps, pn = np.mean(clean ** 2) + 1e-10, np.mean(n ** 2) + 1e-10
    y = clean + n * np.sqrt(ps / (pn * 10 ** (snr / 10)))
    return (y / max(1.0, np.abs(y).max() / 0.95)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", type=int, default=24)
    ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--name", default="libritts-musan")
    ap.add_argument("--snr", type=float, nargs=2, default=(0.0, 10.0))
    ap.add_argument("--reverb", action="store_true", help="add a synthetic room before the noise")
    ap.add_argument("--seed", type=int, default=1208)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = ROOT / "evalset" / a.name
    for d in ("ref_clean", "ref_noisy"):
        (out / d).mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted(SRC.glob("libritts_r_test_clean_*.parquet")):
        t = pq.read_table(f, columns=["id", "speaker_id", "text_normalized", "audio"]).to_pylist()
        rows += t
    by = {}
    for r in rows:
        by.setdefault(r["speaker_id"], []).append(r)
    noises = [load16(p.read_bytes()) for p in sorted((SRC / "noise").glob("noise-*.wav"))]
    noises = [n for n in noises if len(n) > SR]

    items = []
    for spk in sorted(by)[: a.speakers]:
        utts = sorted(by[spk], key=lambda r: r["id"])
        refs = [r for r in utts if 3.0 <= len(r["audio"]["bytes"]) / (24000 * 2) <= 12.0]  # rough length filter
        texts = [r for r in utts if 4 <= len(r["text_normalized"].split()) <= 25]
        pick = rng.permutation(len(refs))[: a.per]
        for i in pick:
            ref = refs[i]
            tgt = next(r for r in texts[int(rng.integers(len(texts))):] + texts if r["id"] != ref["id"])
            clean = load16(ref["audio"]["bytes"])
            if not 3.0 <= len(clean) / SR <= 12.0:
                continue
            snr = float(rng.uniform(*a.snr))
            ni = int(rng.integers(len(noises)))
            src, rt60 = clean, None
            if a.reverb:
                from reuse_lite.data import reverb
                src, rt60 = reverb(clean, rng)
            noisy = mix(src, noises[ni], snr, rng)
            sf.write(out / "ref_clean" / f"{ref['id']}.wav", clean, SR, subtype="FLOAT")
            sf.write(out / "ref_noisy" / f"{ref['id']}.wav", noisy, SR, subtype="FLOAT")
            items.append(dict(id=ref["id"], speaker=spk, snr=round(snr, 2), noise=ni, rt60=rt60,
                              ref_text=ref["text_normalized"], text=tgt["text_normalized"], text_id=tgt["id"]))
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    print(len(items), "items,", len({i["speaker"] for i in items}), "speakers ->", out)


if __name__ == "__main__":
    main()
