"""Speech, noise and rooms for the noise-robust speaker encoder. All 16 kHz int16, in data/encoder (not in git).

    python -m lvw_clone.encoder_data noise          MUSAN point noises from RIRS_NOISES, split train / val / test
    python -m lvw_clone.encoder_data libritts K     LibriTTS-R train.clean.360 shard K (speech/libritts-K.{i16,json})
    python -m lvw_clone.encoder_data fleurs LANG    FLEURS dev split of one language

Kept out of training: the 60 noises of the December test sets, 40 noises for the new test set, 40 for validation,
and one in ten measured rooms. Speech in the test sets comes from LibriTTS-R test splits, whose speakers are not here.
"""
import io
import json
import os
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/encoder"
REUSE = Path(os.environ.get("LVW_REUSE_DATA", ROOT.parent / "ml-lab/re-use-lite-inworld/data"))  # VoiceBank-DEMAND pairs and room responses, already prepared
SR = 16000
HF = "https://huggingface.co/datasets/"


def load16(blob):
    x, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    x = x.mean(1)
    g = np.gcd(sr, SR)
    return signal.resample_poly(x, SR // g, sr // g).astype(np.float32) if sr != SR else x


def write(name, clips):
    """clips: (key, speaker, float audio) -> one int16 file and its index."""
    (OUT / "speech").mkdir(parents=True, exist_ok=True)
    index, pos, tmp = [], 0, OUT / f"speech/{name}.tmp"
    with open(tmp, "wb") as f:
        for key, speaker, x in clips:
            x = x[:8 * SR]
            x = x * min(1.0, 0.99 / (np.abs(x).max() + 1e-9))
            f.write((x * 32767).astype("<i2").tobytes())
            index.append([key, speaker, pos, len(x)])
            pos += len(x)
    tmp.rename(OUT / f"speech/{name}.i16")
    (OUT / f"speech/{name}.json").write_text(json.dumps(index))
    print(name, len(index), "clips", len({i[1] for i in index}), "speakers", round(pos / SR / 3600, 2), "h", flush=True)


def libritts(k, per_speaker=16):
    import pyarrow.parquet as pq
    path = OUT / f"libritts-{k}.parquet"
    OUT.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{HF}mythicinfinity/libritts_r/resolve/main/data/train.clean.360/"
                               f"train.clean.360-{k:05d}-of-00062.parquet", path)
    seen = {}

    def clips():
        for batch in pq.ParquetFile(path).iter_batches(64, columns=["id", "speaker_id", "audio"]):
            for r in batch.to_pylist():
                s = r["speaker_id"]
                if seen.get(s, 0) >= per_speaker or len(r["audio"]["bytes"]) < 3 * 24000 * 2:
                    continue
                seen[s] = seen.get(s, 0) + 1
                yield r["id"], f"libritts-{s}", load16(r["audio"]["bytes"])
    write(f"libritts-{k}", clips())
    path.unlink()  # our own download


def fleurs(lang):
    def clips():
        with urllib.request.urlopen(f"{HF}google/fleurs/resolve/main/data/{lang}/audio/dev.tar.gz") as r, \
                tarfile.open(fileobj=r, mode="r|gz") as t:
            for m in t:
                if m.name.endswith(".wav"):
                    x = load16(t.extractfile(m).read())
                    if len(x) >= 3 * SR and np.abs(x).max() > 0.01:
                        yield m.name, f"fleurs-{lang}", x
    write(f"fleurs-{lang}", clips())


def noise():
    used = {Path(l.strip()).name for l in open(ROOT / "evalset/src/noise_pick.txt") if l.strip()}
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(REUSE / "zips/rooms.zip") as z:
        names = sorted(n for n in z.namelist() if "/pointsource_noises/" in n and n.endswith(".wav"))
        free = [n for n in names if Path(n).name not in used]
        print(len(names) - len(free), "of", len(used), "December test noises found here and left out")
        order = np.random.default_rng(2701).permutation(len(free))
        for split, part in (("test", order[:40]), ("val", order[40:80]), ("train", order[80:])):
            index, blocks, pos = [], [], 0
            for i in sorted(part):
                x = load16(z.read(free[i]))[:30 * SR]
                if len(x) < SR // 2 or np.abs(x).max() < 1e-3:
                    continue
                x = x / np.abs(x).max() * 0.99
                blocks.append((x * 32767).astype("<i2"))
                index.append([Path(free[i]).name, pos, len(x)])
                pos += len(x)
            np.concatenate(blocks).tofile(OUT / f"noise-{split}.i16")
            (OUT / f"noise-{split}.json").write_text(json.dumps(index))
            print("noise", split, len(index), round(pos / SR / 60, 1), "min", flush=True)


if __name__ == "__main__":
    kind, *rest = sys.argv[1:]
    {"noise": noise, "libritts": lambda: libritts(int(rest[0])), "fleurs": lambda: fleurs(rest[0])}[kind]()
