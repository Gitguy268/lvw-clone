"""The big cleaners of the comparison, in front of the original encoder: NVIDIA RE-USE (9.6M) and Inworld Voice Isolator v1.5.

    python -m lvw_clone.clean_refs reuse|isolator --set libritts-other [--limit N]
"""
import argparse
import json
import time

import numpy as np
import soundfile as sf
import torch

from .eval_clone import ROOT, SR, chunked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("system", choices=["reuse", "isolator"])
    ap.add_argument("--set", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--clean", action="store_true", help="run over the clean samples (no-harm check) -> ref_clean_<system>")
    a = ap.parse_args()
    es, dev = ROOT / "evalset" / a.set, "mps"
    torch.mps.set_per_process_memory_fraction(.5)
    if a.system == "reuse":
        from reuse_lite.model import enhance, load_student
        net, cfg = load_student(str(ROOT / "models/re-use"), dev)
        run = lambda x: chunked(lambda w: enhance(net, cfg, torch.from_numpy(w)[None].to(dev), SR)[0].cpu().numpy(), x)
    else:
        from inworld import voice_isolation
        iso = voice_isolation.VoiceIsolator(device=dev)  # default policy: keep the main speaker
        run = lambda x: np.asarray(iso.isolate(torch.from_numpy(x)[None], SR).cpu()).reshape(-1)[:len(x)]
    out = es / (f"ref_clean_{a.system}" if a.clean else f"ref_{a.system}")
    out.mkdir(exist_ok=True)
    t = time.time()
    for it in [json.loads(l) for l in open(es / "items.jsonl")][:a.limit]:
        dst = out / f"{it['id']}.wav"
        if dst.exists():
            continue
        x, _ = sf.read(es / ("ref_clean" if a.clean else "ref_noisy") / f"{it['id']}.wav", dtype="float32")
        with torch.no_grad():
            y = run(x)
        assert len(y) == len(x) and np.isfinite(y).all(), (len(y), len(x))
        sf.write(dst.with_suffix(".tmp.wav"), y, SR, subtype="FLOAT")
        dst.with_suffix(".tmp.wav").rename(dst)
        torch.mps.empty_cache()
    print(a.system, a.set, round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
