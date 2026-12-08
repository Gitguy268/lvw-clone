"""Fine-tune RE-USE-Lite-Inworld so cleaned reference clips keep the speaker's ZONOS3 (MECT-B2) embedding.

Loss = enhancement distance to the clean crop (the RE-USE-Lite-Inworld loss) + SPK * (1 - cos(MECT(out), MECT(clean))).
16 kHz only: the cloning pipeline always resamples the reference to 16 kHz. Resumable; runs on MPS.

    python -m lvw_clone.train [--steps N] [--out DIR] [--smoke]
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from reuse_lite.data import Buckets
from reuse_lite.model import enhance_batch, load_student, student_config
from lvw_clone.mect import embed_batch, load_mect

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("LVW_DATA", "/Volumes/SDrive/re-use-lite/data"))
SR = 16000
SPK = 0.5
SEED = 81226


def distance(estimate, target, rate=SR):
    # Same as RE-USE-Lite-Inworld training/training.py: normalised by the reference RMS.
    scale = target.square().mean(-1, keepdim=True).sqrt().clamp_min(0.005)
    est, ref = estimate / scale, target / scale
    loss = 0.1 * (est - ref).abs().mean(-1)
    for window_ms in (16, 40):
        n = rate * window_ms // 1000
        window = torch.hann_window(n, device=ref.device)

        def spec(w):
            z = torch.stft(w, n, hop_length=n // 4, window=window, return_complex=True)
            mag = z.abs().clamp_min(1e-5)
            return mag.pow(0.35), z * mag.pow(-0.65)

        a, za = spec(est)
        b, zb = spec(ref)
        loss = loss + 0.4 * (a - b).abs().mean((1, 2)) + 0.1 * (za - zb).abs().mean((1, 2))
    return loss.mean()


def spk_loss(mect, out, clean):
    dev = next(mect.parameters()).device
    out, clean = out.to(dev), clean.to(dev)  # grads cross devices
    with torch.no_grad():
        target = embed_batch(mect, clean)
    return (1 - F.cosine_similarity(embed_batch(mect, out), target, dim=-1)).mean()


def validate(net, cfg, mect, valid, dev, batch):
    net.eval()
    b = valid.b[SR]
    ids = np.arange(len(b["meta"]))
    d, s, raw = [], [], []
    with torch.no_grad():
        for i in range(0, len(ids), batch):
            j = ids[i:i + batch]
            x = torch.from_numpy(np.array(b["noisy"][j])).to(dev)
            c = torch.from_numpy(np.array(b["clean"][j])).to(dev)
            out = enhance_batch(net, cfg, x, SR)
            d.append(float(distance(out, c)))
            s.append(float(spk_loss(mect, out, c)))
            raw.append(float(spk_loss(mect, x, c)))
    net.train()
    return dict(distance=float(np.mean(d)), spk=float(np.mean(s)), spk_noisy=float(np.mean(raw)))


def save_weights(net, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "model.safetensors.tmp"
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(tmp))
    os.replace(tmp, out / "model.safetensors")
    (out / "config.json").write_text(json.dumps(student_config(cfg, cfg["model_cfg"]["num_tfmamba"]), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--out", default=str(ROOT / "runs/r1"))
    ap.add_argument("--smoke", action="store_true", help="2 steps, validation on 4 clips")
    ap.add_argument("--init", default=str(ROOT / "base"), help="starting weights (folder with config + safetensors)")
    ap.add_argument("--spk", type=float, default=SPK, help="speaker-loss weight")
    ap.add_argument("--lr", type=float, default=3e-5, help="peak learning rate (cosine to 4e-6)")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps")
    ap.add_argument("--stop-at", type=int, default=None, help="end early at this step (the schedule still spans --steps)")
    ap.add_argument("--max-dist", type=float, default=None,
                    help="checkpoints whose val distance exceeds this are never 'best' (default: 1.03 x step 0)")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    train, valid = Buckets(str(DATA / "train")), Buckets(str(DATA / "train_val"))
    assert not ({r["id"] for r in train.b[SR]["meta"]} & {r["id"] for r in valid.b[SR]["meta"]})
    if a.smoke:
        valid.b[SR] = {k: (v[:4] if k != "info" else v) for k, v in valid.b[SR].items()}
        a.steps, a.every = 2, 1
    net, cfg = load_student(a.init, dev)
    # recompute each TFMamba block in backward: without this one step needs ~13 GB on MPS (2026-12-08)
    for blk in net.TSMamba:
        blk.forward = (lambda f: (lambda x: checkpoint(f, x, use_reentrant=False)))(blk.forward)
    mect = load_mect(os.environ.get("LVW_MECT_DEV", dev))
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.005)

    state_path = out / "resume.pt"
    step, history, best = 0, [], float("inf")
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        step, history, best = st["step"], st["history"], st["best"]
        print(f"resumed at step {step}", flush=True)
    if not history:
        history.append(dict(step=0, **validate(net, cfg, mect, valid, dev, a.batch)))
        print("val", history[-1], flush=True)
        best = history[-1]["spk"]
        save_weights(net, cfg, out / "best")

    max_dist = a.max_dist or 1.03 * history[0]["distance"]
    bucket = train.b[SR]
    net.train()
    t0 = time.time()
    while step < (a.stop_at or a.steps):
        for g in opt.param_groups:
            g["lr"] = 4e-6 + (a.lr - 4e-6) * (1 + math.cos(math.pi * step / a.steps)) / 2
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            rows = np.sort(rng.integers(len(bucket["meta"]), size=a.batch))
            x = torch.from_numpy(np.array(bucket["noisy"][rows])).to(dev)
            c = torch.from_numpy(np.array(bucket["clean"][rows])).to(dev)
            y = enhance_batch(net, cfg, x, SR)
            ld, ls = distance(y, c), spk_loss(mect, y, c)
            ((ld + a.spk * ls) / a.accum).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        step += 1
        n = 1 if a.smoke else 25
        if step % 25 == 0 or a.smoke:
            print(f"step {step} dist {ld.item():.4f} spk {ls.item():.4f} {(time.time() - t0) / n:.2f}s/step", flush=True)
            t0 = time.time()
        if step % a.every == 0 or step == a.steps:
            v = dict(step=step, **validate(net, cfg, mect, valid, dev, a.batch))
            history.append(v)
            print("val", v, flush=True)
            t0 = time.time()
            # best = lowest speaker loss among checkpoints that keep the enhancement distance near the start
            if v["spk"] < best and v["distance"] <= max_dist:
                best = v["spk"]
                save_weights(net, cfg, out / "best")
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), step=step, rng=rng.bit_generator.state,
                            torch_rng=torch.get_rng_state(), best=best, history=history), out / "resume.tmp")
            os.replace(out / "resume.tmp", state_path)
            (out / "validation.json").write_text(json.dumps(history, indent=2))
    print("done", step, "best", best, flush=True)


if __name__ == "__main__":
    main()
