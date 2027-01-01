"""The second gate set, built after the first was used up: nothing in it was used for training or for a choice.

LibriTTS-R dev.other speakers, MUSAN sound-bible noises (two were in the December sets and are left out) and measured rooms of the
MIT impulse response survey (Traer and McDermott 2016). Same three kinds of damage as encoder_evalset.py.

    python -m lvw_clone.encoder_gateset fetch | build      -> evalset/gate-other
"""
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal

from .encoder_data import HF, ROOT, SR, load16
from .encoder_evalset import phone
from .evalset import mix

SRC = ROOT / "evalset/src"
PARQUET = [SRC / f"libritts_r_dev_other_{k}.parquet" for k in range(2)]


def get(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)


def fetch():
    used = {l.strip() for l in open(SRC / "noise_pick.txt")}
    jobs = [(f"{HF}mythicinfinity/libritts_r/resolve/main/data/dev.other/dev.other-{k:05d}-of-00002.parquet", p) for k, p in enumerate(PARQUET)]
    jobs += [(f"{HF}bilguun/musan-noise/resolve/main/{n}", SRC / "gate-noise" / n.split("/")[-1])
             for n in map(str.strip, open(SRC / "noise_list.txt")) if "sound-bible" in n and n not in used]
    repo = "davidscripka/MIT_environmental_impulse_responses"
    names = [s["rfilename"] for s in json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}"))["siblings"]]
    jobs += [(f"{HF}{repo}/resolve/main/{n}", SRC / "gate-rooms" / n.split("/")[-1]) for n in names if n.endswith(".wav")]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda j: get(*j), jobs))
    print(len(jobs), "files")


def build():
    out, rng, by = ROOT / "evalset/gate-other", np.random.default_rng(20270102), {}
    for f in PARQUET:
        for r in pq.read_table(f, columns=["id", "speaker_id", "text_normalized", "audio"]).to_pylist():
            by.setdefault(r["speaker_id"], []).append(r)
    wavs = lambda d: {p.name: load16(p.read_bytes()) for p in sorted((SRC / d).glob("*.wav")) if not p.name.startswith("._")}
    noises = [(k, x[:30 * SR]) for k, x in wavs("gate-noise").items() if len(x) > SR and np.abs(x).max() > 1e-3]
    rooms = list(wavs("gate-rooms").items())
    for d in ("ref_clean", "ref_noisy"):
        (out / d).mkdir(parents=True, exist_ok=True)
    items = []
    for spk in sorted(by):
        refs = [r for r in by[spk] if 3 <= len(r["audio"]["bytes"]) / 48000 <= 12]
        picks = [refs[i] for i in rng.permutation(len(refs))[:3]]
        texts = [r for r in by[spk] if 6 <= len(r["text_normalized"].split()) <= 25 and r["id"] not in {p["id"] for p in picks}]
        for kind, ref in zip(("noise", "room", "phone"), picks if texts else ()):
            clean, tgt = load16(ref["audio"]["bytes"]), texts[int(rng.integers(len(texts)))]
            noise, n = noises[int(rng.integers(len(noises)))]
            snr, room, y = float(rng.uniform(*{"noise": (0, 10), "room": (-5, 5), "phone": (5, 15)}[kind])), None, clean
            if kind == "room":
                room, h = rooms[int(rng.integers(len(rooms)))]
                y = signal.fftconvolve(clean, h[int(np.abs(h).argmax()):])[:len(clean)].astype(np.float32)
                y *= np.sqrt(np.mean(clean ** 2) / (np.mean(y ** 2) + 1e-12))
            y = mix(y, n, snr, rng)
            y = phone(y) if kind == "phone" else y
            sf.write(out / f"ref_clean/{ref['id']}.wav", clean, SR, subtype="FLOAT")
            sf.write(out / f"ref_noisy/{ref['id']}.wav", y, SR, subtype="FLOAT")
            items.append(dict(id=ref["id"], speaker=spk, kind=kind, snr=round(snr, 2), noise=noise, room=room, text=tgt["text_normalized"]))
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    print(len(items), "items", len({i["speaker"] for i in items}), "speakers", len(noises), "noises", len(rooms), "rooms")


if __name__ == "__main__":
    {"fetch": fetch, "build": build}[sys.argv[1]]()
