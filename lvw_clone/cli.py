"""Clean a voice sample, or clone it with any ZONOS3-Mini server (MLX, ggml, SGLang: they share one API).

    python -m lvw_clone.cli clean sample.wav -o cleaned.wav [--model DIR]
    python -m lvw_clone.cli clone --ref sample.wav --text "Hello there." -o speech.wav [--server URL] [--clean]

clone sends the sample as it is unless --clean is given: in the evaluation the raw sample cloned as well or better.
--model takes a local folder or a Hugging Face repo (default Lucasgitguy-co/LvW-Clone).
"""
import argparse
import base64
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

SR = 16000
DEFAULT_MODEL = "Lucasgitguy-co/LvW-Clone"


def model_folder(model):
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, allow_patterns=["config.json", "model.safetensors"]))


def load16(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        g = np.gcd(sr, SR)
        x = signal.resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def clean(x, model_dir):
    import torch
    from reuse_lite.model import enhance, load_student
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    net, cfg = load_student(str(model_folder(model_dir)), dev)
    return enhance(net, cfg, torch.from_numpy(x)[None].to(dev), SR)[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clean")
    c.add_argument("audio")
    c.add_argument("-o", "--out", required=True)
    g = sub.add_parser("clone")
    g.add_argument("--ref", required=True)
    g.add_argument("--text", required=True)
    g.add_argument("-o", "--out", required=True)
    g.add_argument("--server", default="http://127.0.0.1:1919")
    g.add_argument("--language", default="en_us")
    g.add_argument("--seed", type=int)
    g.add_argument("--clean", action="store_true", help="run the cleaner on the sample first")
    for p in (c, g):
        p.add_argument("--model", default=DEFAULT_MODEL, help="folder with config.json + model.safetensors, or a HF repo")
    a = ap.parse_args()

    x = load16(a.audio if a.cmd == "clean" else a.ref)
    if a.cmd == "clean":
        sf.write(a.out, clean(x, a.model), SR, subtype="FLOAT")
        return
    y = clean(x, a.model) if a.clean else x
    buf = io.BytesIO()
    sf.write(buf, y[: 60 * SR], SR, format="WAV", subtype="PCM_16")
    body = dict(text=a.text, language=a.language, stream=False, format="wav", seed=a.seed,
                speaker_mode="embedding", speaker_audio_base64=base64.b64encode(buf.getvalue()).decode())
    req = urllib.request.Request(a.server.rstrip("/") + "/v2/generate", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        Path(a.out).write_bytes(r.read())


if __name__ == "__main__":
    main()
