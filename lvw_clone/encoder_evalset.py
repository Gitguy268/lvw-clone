"""New held-out test set for the speaker encoder: LibriTTS-R test.other speakers, unused noises and measured rooms.

Writes evalset/libritts-other/{ref_clean,ref_noisy}/<id>.wav and items.jsonl, in the layout of evalset.py.
Three references per speaker, one of each kind: noise (0..10 dB), room (-5..5 dB in a measured room), and phone (5..15 dB,
300-3400 Hz, 8 kHz mu-law). The phone kind uses a codec that training never saw.

    python -m lvw_clone.encoder_evalset
"""
import json
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal

from .encoder_data import HF, OUT, REUSE, ROOT, SR, load16
from .evalset import mix


def phone(x):
    y = signal.sosfiltfilt(signal.butter(4, [300, 3400], "bandpass", fs=SR, output="sos"), x)
    y = signal.resample_poly(y, 1, 2)
    y = np.clip(y / (np.abs(y).max() + 1e-9) * .8, -1, 1)
    code = np.round((np.sign(y) * np.log1p(255 * np.abs(y)) / np.log(256) + 1) * 127.5) / 127.5 - 1
    y = np.sign(code) * (256 ** np.abs(code) - 1) / 255
    return signal.resample_poly(y, 2, 1)[:len(x)].astype(np.float32)


def main():
    src, out = ROOT / "evalset/src", ROOT / "evalset/libritts-other"
    rows = []
    for k in range(3):
        f = src / f"libritts_r_test_other_{k}.parquet"
        if not f.exists():
            urllib.request.urlretrieve(f"{HF}mythicinfinity/libritts_r/resolve/main/data/test.other/"
                                       f"test.other-{k:05d}-of-00003.parquet", f.with_suffix(".part"))
            f.with_suffix(".part").rename(f)
        rows += pq.read_table(f, columns=["id", "speaker_id", "text_normalized", "audio"]).to_pylist()
    by = {}
    for r in rows:
        by.setdefault(r["speaker_id"], []).append(r)
    rng = np.random.default_rng(20270101)
    audio, index = np.fromfile(OUT / "noise-test.i16", "<i2"), json.loads((OUT / "noise-test.json").read_text())
    rooms = np.load(REUSE / "upload/rooms.npy", mmap_mode="r")
    real = [r for r in json.loads((REUSE / "upload/rooms.json").read_text()) if "simulated" not in r[0]]
    held = real[::10][1::2]  # as in train_encoder.Data
    for d in ("ref_clean", "ref_noisy"):
        (out / d).mkdir(parents=True, exist_ok=True)
    items = []
    for spk in sorted(by):
        utts = sorted(by[spk], key=lambda r: r["id"])
        refs = [r for r in utts if 3 <= len(r["audio"]["bytes"]) / 48000 <= 12]
        texts = [r for r in utts if 6 <= len(r["text_normalized"].split()) <= 25]
        picks = [refs[i] for i in rng.permutation(len(refs))[:3]]
        for kind, ref in zip(("noise", "room", "phone"), picks):
            pool = [t for t in texts if t["id"] not in {p["id"] for p in picks}]
            if not pool:
                continue
            tgt = pool[int(rng.integers(len(pool)))]
            clean = load16(ref["audio"]["bytes"])
            ni, room, y = int(rng.integers(len(index))), None, clean
            _, a, n = index[ni]
            snr = float(rng.uniform(*{"noise": (0, 10), "room": (-5, 5), "phone": (5, 15)}[kind]))
            if kind == "room":
                room, ra, rn = held[int(rng.integers(len(held)))]
                r = np.asarray(rooms[ra:ra + rn], np.float32)
                y = signal.fftconvolve(clean, r[int(np.abs(r).argmax()):])[:len(clean)].astype(np.float32)
                y *= np.sqrt(np.mean(clean ** 2) / (np.mean(y ** 2) + 1e-12))
            y = mix(y, audio[a:a + n].astype(np.float32) / 32768, snr, rng)
            if kind == "phone":
                y = phone(y)
            sf.write(out / "ref_clean" / f"{ref['id']}.wav", clean, SR, subtype="FLOAT")
            sf.write(out / "ref_noisy" / f"{ref['id']}.wav", y, SR, subtype="FLOAT")
            items.append(dict(id=ref["id"], speaker=spk, kind=kind, snr=round(snr, 2), noise=index[ni][0], room=room,
                              ref_text=ref["text_normalized"], text=tgt["text_normalized"], text_id=tgt["id"]))
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    print(len(items), "items,", len({i["speaker"] for i in items}), "speakers ->", out)


if __name__ == "__main__":
    main()
