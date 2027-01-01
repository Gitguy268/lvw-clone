"""Teach ZONOS3-Mini's speaker encoder (MECT-B2) to give a noisy sample the embedding of the clean one.

Teacher: the original encoder on the clean crop. Student: the same network, started from the same weights, on a damaged
copy of that crop. Batch-norm statistics stay fixed, so the result is a drop-in replacement with the same tensors.

    python -m lvw_clone.train_encoder --out runs/enc1 --steps 4000 [--speech vbd] [--hours 5]
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi
from scipy import signal
from torch.utils.checkpoint import checkpoint

from .encoder_data import OUT, REUSE, SR
from .mect import load_mect

VAL_SPEAKERS = {"p237", "p361", "p287", "p226"}


class Data:
    def __init__(self, speech):
        self.clips = []
        up = REUSE / "upload"
        self.vbd = {k: np.memmap(up / f"{k}.i16", "<i2", "r") for k in ("clean", "noisy")}
        vbd = [(self.vbd["clean"], a, n, k.split("_")[0]) for k, a, n in json.loads((up / "speech.json").read_text()) if n >= 2 * SR]
        self.val = [c for c in vbd if c[3] in VAL_SPEAKERS]
        self.clips = [c for c in vbd if c[3] not in VAL_SPEAKERS]
        self.demand = self.clips
        if speech == "all":
            # a quarter VoiceBank, the rest from the many-speaker sets
            other = []
            for j in sorted((OUT / "speech").glob("*.json")):
                if j.name.startswith("._"):
                    continue
                audio = np.memmap(j.with_suffix(".i16"), "<i2", "r")
                other += [(audio, a, n, s) for _, s, a, n in json.loads(j.read_text())]
            self.clips = self.clips[::max(1, 3 * len(self.clips) // len(other))] + other
        self.rooms = np.load(up / "rooms.npy", mmap_mode="r")
        rooms = [(k, int(a), int(n)) for k, a, n in json.loads((up / "rooms.json").read_text())]
        real = [r for r in rooms if "simulated" not in r[0]]
        held = real[::10]  # every other one is for validation, the rest for the test set (encoder_evalset.py)
        self.room = {"train": [r for r in rooms if r not in held], "val": held[::2], "test": held[1::2]}
        self.noise = {s: (np.fromfile(OUT / f"noise-{s}.i16", "<i2"), json.loads((OUT / f"noise-{s}.json").read_text()))
                      for s in ("train", "val")}
        print(len(self.clips), "clips", len({c[3] for c in self.clips}), "speakers/sets", flush=True)

    @staticmethod
    def crop(audio, a, n, size, rng):
        s = int(rng.integers(0, max(1, n - size + 1)))
        x = audio[a + s:a + min(n, s + size)].astype(np.float32) / 32768
        return np.pad(x, (0, size - len(x)), mode="wrap") if len(x) < size else x

    def make_noise(self, size, rng, split):
        kind = rng.random()
        if split == "train" and kind < .2:  # DEMAND, recovered as noisy minus clean
            _, a, n, _ = self.demand[int(rng.integers(len(self.demand)))]
            return self.crop(self.vbd["noisy"], a, n, size, np.random.default_rng(0)) - self.crop(self.vbd["clean"], a, n, size, np.random.default_rng(0))
        if kind < .35:  # babble
            pool = self.clips if split == "train" else self.val
            return sum(self.crop(*pool[int(rng.integers(len(pool)))][:3], size, rng) for _ in range(int(rng.integers(3, 8))))
        audio, index = self.noise[split]
        x = np.zeros(size, np.float32)
        for _ in range(int(rng.integers(1, 3))):
            _, a, n = index[int(rng.integers(len(index)))]
            x += self.crop(audio, a, n, size, rng)
        return x

    def damage(self, x, rng, level, split="train"):
        """level: clean, mild (noise only) or harsh (-5..5 dB in a room), or any (everything mixed, for training)."""
        size, y = len(x), x
        if level == "clean":
            return x
        if level == "harsh" or (level == "any" and rng.random() < .5):
            _, a, n = self.room[split][int(rng.integers(len(self.room[split])))]
            r = np.asarray(self.rooms[a:a + n], np.float32)
            r = r[int(np.abs(r).argmax()):]
            y = signal.fftconvolve(y, r)[:size]
        if level != "any" or rng.random() < .85:
            lo, hi = {"mild": (0, 10), "harsh": (-5, 5), "any": (-7, 18)}[level]
            n = self.make_noise(size, rng, split)
            y = y + n * np.sqrt((np.mean(y ** 2) + 1e-10) / (np.mean(n ** 2) + 1e-10) / 10 ** (rng.uniform(lo, hi) / 10))
        if level == "any":
            if rng.random() < .2:
                y = signal.sosfilt(signal.butter(6, rng.uniform(2500, 7000), "low", fs=SR, output="sos"), y)
            if rng.random() < .1:
                y = signal.sosfilt(signal.butter(2, rng.uniform(100, 350), "high", fs=SR, output="sos"), y)
            if rng.random() < .1:
                t = np.abs(y).max() * rng.uniform(.15, .6)
                y = np.clip(y, -t, t)
        return (y / (np.abs(y).max() + 1e-9) * rng.uniform(.1, .95)).astype(np.float32)


def fbank(x):
    f = kaldi.fbank(torch.from_numpy(np.ascontiguousarray(x))[None] * 32768, num_mel_bins=80, window_type="hamming",
                    dither=0.0, energy_floor=0.0, sample_frequency=float(SR))
    return (f - f.mean(0)).T


def forward(m, f, ckpt=False):
    """VPR.forward without its CMN (fbank does it), with a gradient checkpoint per block to fit in memory."""
    b = m.feature_extractor
    x, feats = b.head(f[:, None]), []
    for stage in (b.mect_block1, b.mect_block2, b.mect_block3, b.mect_block4):
        for block in stage:
            x = checkpoint(block, x, use_reentrant=False) if ckpt else block(x)
        feats.append(x.permute(0, 2, 1, 3).reshape(x.size(0), -1, x.size(-1)))
    return m.linear(m.bn(m.encoding_layers(b.dense3(torch.stack(feats, 1)))))


def val_batches(data, n=96, seconds=4):
    out = {}
    for level in ("clean", "mild", "harsh"):
        rng = np.random.default_rng(99)
        rows = []
        for i in range(n):
            c = data.val[int(rng.integers(len(data.val)))]
            x = data.crop(*c[:3], seconds * SR, rng)
            rows.append((fbank(data.damage(x, rng, level, "val")), fbank(x)))
        out[level] = [torch.stack(t) for t in zip(*rows)]
    return out


@torch.no_grad()
def validate(student, val, targets, dev):
    return {k: round(float(torch.cat([F.cosine_similarity(forward(student, f[i:i + 8].to(dev)), targets[k][i:i + 8])
                                      for i in range(0, len(f), 8)]).mean()), 4) for k, (f, _) in val.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--stop", type=int, help="stop after this step of the schedule")
    ap.add_argument("--hours", type=float, default=99)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--init", help="resume.pt of an earlier run to start from")
    ap.add_argument("--contrast", type=float, default=0, help="weight of the loss that keeps a voice apart from other voices")
    ap.add_argument("--workers", type=int, default=0, help="processes that prepare audio (Linux only)")
    ap.add_argument("--val", type=int, default=96, help="validation clips per level")
    ap.add_argument("--speech", choices=["vbd", "all"], default="all")
    ap.add_argument("--chunk", type=int, default=4, help="seconds of audio per backward pass; above 5 it saves memory with checkpoints, 20 percent slower")
    ap.add_argument("--memory", type=float, default=.45, help="share of MPS memory; above it the run stops instead of swapping")
    a = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "mps":
        torch.mps.set_per_process_memory_fraction(a.memory)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = Data(a.speech)
    teacher = load_mect(dev).model
    student = copy.deepcopy(teacher).requires_grad_(True)
    opt = torch.optim.AdamW(student.parameters(), a.lr, weight_decay=1e-4, betas=(.9, .999))
    lr = lambda s: min(1, (s + 1) / 100) * (.02 + .98 * .5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
    if a.init:
        student.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)["model"])
    average = copy.deepcopy(student).requires_grad_(False)  # running mean of the weights, this is what gets released
    step, log = 0, []
    if (out / "resume.pt").exists():
        st = torch.load(out / "resume.pt", map_location=dev, weights_only=True)
        student.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); average.load_state_dict(st["average"]); step = st["step"]
        log = json.loads((out / "log.json").read_text())

    val = val_batches(data, a.val)
    with torch.no_grad():
        targets = {k: torch.cat([forward(teacher, c[i:i + 8].to(dev)) for i in range(0, len(c), 8)]) for k, (_, c) in val.items()}
    if not log:
        log.append(dict(step=0, **validate(teacher, val, targets, dev)))
        print(log[-1], flush=True)

    class Batches(torch.utils.data.Dataset):
        def __len__(self):
            return a.steps

        def __getitem__(self, s):
            rng = np.random.default_rng([2701, s])
            size = int(rng.choice([2, 3, 4, 5], p=[.2, .3, .3, .2])) * SR
            pairs = []
            for _ in range(a.batch * 3 * SR // size):  # the same amount of audio in every batch
                x = data.crop(*data.clips[int(rng.integers(len(data.clips)))][:3], size, rng)
                pairs.append((fbank(data.damage(x, rng, "clean" if rng.random() < .12 else "any")), fbank(x)))
            return [torch.stack(t) for t in zip(*pairs)]

    first = step
    batches = iter(torch.utils.data.DataLoader(Batches(), batch_size=None, sampler=range(step, a.steps), num_workers=a.workers,
                                               multiprocessing_context="fork" if a.workers else None))
    bank = torch.zeros(0, 192, device=dev)  # clean embeddings of recent clips, the other voices of the contrastive loss
    amp = torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda")

    def save():
        torch.save(dict(model=student.state_dict(), average=average.state_dict(), opt=opt.state_dict(), step=step), out / "resume.tmp")
        (out / "resume.tmp").rename(out / "resume.pt")
        (out / "log.json").write_text(json.dumps(log, indent=1))

    start, run = time.time(), []
    last = min(a.stop or a.steps, a.steps)
    while step < last and time.time() - start < a.hours * 3600:
        noisy, clean = next(batches)
        for g in opt.param_groups:
            g["lr"] = float(a.lr * lr(step))  # a NumPy number in the checkpoint would block the safe loader
        opt.zero_grad()
        cosines, fresh, part = [], [], max(1, a.chunk * 100 // noisy.shape[-1])  # batch norm is fixed, so parts give the same gradient
        for i in range(0, len(noisy), part):
            with torch.no_grad(), amp:
                want = forward(teacher, clean[i:i + part].to(dev)).float()
            with amp:
                got = forward(student, noisy[i:i + part].to(dev), ckpt=a.chunk > 5)
            got = got.float()
            cos = F.cosine_similarity(got, want)
            length = (got - want).square().sum(1) / want.square().sum(1)  # the TTS also sees the length
            each = 1 - cos + .1 * length
            if a.contrast and len(bank) > 256:
                w, u = F.normalize(want, dim=-1), F.normalize(got, dim=-1)
                other = (u @ bank.T / .1).masked_fill(w @ bank.T > .5, -1e4)  # above .5 it may be the same voice
                each = each + a.contrast * (torch.logsumexp(torch.cat([cos[:, None] / .1, other], 1), 1) - cos / .1)
            (each.sum() / len(noisy)).backward()
            fresh.append(F.normalize(want, dim=-1))
            cosines.append(cos.detach())
        cos = torch.cat(cosines)
        bank = torch.cat([bank, *fresh])[-4096:]
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise SystemExit(f"step {step}: gradient is not finite")
        opt.step()
        step += 1
        keep = min(.998, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(student.parameters()), 1 - keep)
        run.append(float(cos.mean()))
        if step % 25 == 0:
            print(f"{step} cos {np.mean(run[-25:]):.4f} {(time.time() - start) / (step - first):.2f} s/step", flush=True)
        if step % a.every == 0 or step == last:
            log.append(dict(step=step, train=round(float(np.mean(run[-a.every:])), 4), **validate(average, val, targets, dev), last=validate(student, val, targets, dev)))
            print(log[-1], flush=True)
            save()
    save()


if __name__ == "__main__":
    main()
