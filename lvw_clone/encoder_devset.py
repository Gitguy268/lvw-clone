"""Development set for choices about the speaker encoder: dev.clean speakers, validation noises and rooms, -5..5 dB.

    python -m lvw_clone.encoder_devset      -> evalset/dev-room
"""
import json
import urllib.request

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal

from .encoder_data import HF, OUT, REUSE, ROOT, SR, load16
from .evalset import mix


def main(per=3, n=48):
    out, rng, by = ROOT / "evalset/dev-room", np.random.default_rng(48), {}
    for k in (0, 2):
        f = ROOT / f"evalset/src/libritts_r_dev_clean_{k}.parquet"
        if not f.exists():
            urllib.request.urlretrieve(f"{HF}mythicinfinity/libritts_r/resolve/main/data/dev.clean/dev.clean-{k:05d}-of-00004.parquet", f.with_suffix(".part"))
            f.with_suffix(".part").rename(f)
        for r in pq.read_table(f, columns=["id", "speaker_id", "text_normalized", "audio"]).to_pylist():
            by.setdefault(r["speaker_id"], []).append(r)
    audio, index = np.fromfile(OUT / "noise-val.i16", "<i2"), json.loads((OUT / "noise-val.json").read_text())
    rooms = np.load(REUSE / "upload/rooms.npy", mmap_mode="r")
    held = [r for r in json.loads((REUSE / "upload/rooms.json").read_text()) if "simulated" not in r[0]][::10][::2]
    for d in ("ref_clean", "ref_noisy"):
        (out / d).mkdir(parents=True, exist_ok=True)
    items = []
    for spk in sorted(by):
        refs = [r for r in by[spk] if 3 <= len(r["audio"]["bytes"]) / 48000 <= 12]
        picks = [refs[i] for i in rng.permutation(len(refs))[:per]]
        texts = [r for r in by[spk] if 6 <= len(r["text_normalized"].split()) <= 20 and r["id"] not in {p["id"] for p in picks}]
        for ref in picks if texts else ():
            clean, tgt = load16(ref["audio"]["bytes"]), texts[int(rng.integers(len(texts)))]
            _, a, m = held[int(rng.integers(len(held)))]
            r = np.asarray(rooms[a:a + m], np.float32)
            y = signal.fftconvolve(clean, r[int(np.abs(r).argmax()):])[:len(clean)].astype(np.float32)
            y *= np.sqrt(np.mean(clean ** 2) / (np.mean(y ** 2) + 1e-12))
            _, a, m = index[int(rng.integers(len(index)))]
            snr = float(rng.uniform(-5, 5))
            sf.write(out / f"ref_clean/{ref['id']}.wav", clean, SR, subtype="FLOAT")
            sf.write(out / f"ref_noisy/{ref['id']}.wav", mix(y, audio[a:a + m].astype(np.float32) / 32768, snr, rng), SR, subtype="FLOAT")
            items.append(dict(id=ref["id"], speaker=spk, snr=round(snr, 2), text=tgt["text_normalized"]))
    items = [items[i] for i in sorted(rng.permutation(len(items))[:n])]
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    print(len(items), "items", len({i["speaker"] for i in items}), "speakers")


if __name__ == "__main__":
    main()
