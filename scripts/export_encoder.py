"""Write the noise-robust speaker encoder as files that ZONOS3-Mini loads in place of its own.

    python scripts/export_encoder.py runs/enc3/resume.pt --out out/encoder

lvw-clone-encoder[-light].pth + ...-registry.json   Python servers (ZONOS3_SPEAKER_ENCODER_REGISTRY)
lvw-clone-encoder.gguf                                   MLX and ggml servers (--spk-encoder)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ZONOS = ROOT / "upstream/ZONOS3-Mini"
NAME = "LvW-Clone v2 speaker encoder (fine-tuned from ZONOS3-Mini ownmect_s2, MECT-B2, 192-d)"

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--out", default="out/encoder")
ap.add_argument("--half", action="store_true", help="weights halfway between Zyphra's encoder and the trained one (the light version)")
a = ap.parse_args()
out = Path(a.out).resolve()
out.mkdir(parents=True, exist_ok=True)
state = torch.load(a.run, map_location="cpu", weights_only=True)
print("step", state["step"])
weights = {f"model.{k}": v.contiguous().clone() for k, v in state["average"].items()}
stem = "lvw-clone-encoder-light" if a.half else "lvw-clone-encoder"
if a.half:
    first = torch.load(ROOT / "models/zonos3-mini/speaker_encoders/ownmect_s2/ckpt_0037.pth", map_location="cpu", weights_only=True)["modules"]["spk_model"]
    weights = {k: torch.lerp(first[k], v, .5) if v.is_floating_point() else v for k, v in weights.items()}
pth = out / f"{stem}.pth"
torch.save(weights, pth)
registry = json.loads((ZONOS / "model/src/zonos3/registries/speaker_encoder_registry.json").read_text())
entry = {k: v for k, v in registry["ownmect_s2"].items() if k != "provenance"}
entry.update(description=NAME, checkpoint=str(pth), sha256=hashlib.sha256(pth.read_bytes()).hexdigest())
env = {**os.environ, "PYTHONPATH": str(ZONOS / "model/src")}
local, raw, gguf = out / "registry.tmp", out / "raw.tmp", out / f"{stem}.gguf"
local.write_text(json.dumps({"ownmect_s2": entry}))
subprocess.run([sys.executable, str(ZONOS / "tools/convert_gguf.py"), "speaker-encoder", str(pth), "-o", str(raw), "--registry", str(local)], check=True, env=env)
subprocess.run([sys.executable, "-m", "gguf.scripts.gguf_new_metadata", "--force", "--general-name", NAME, str(raw), str(gguf)], check=True)
raw.unlink()
local.unlink()
entry["checkpoint"] = f"hf://Lucasgitguy-co/LvW-Clone/encoder/{stem}.pth"
(out / f"{stem}-registry.json").write_text(json.dumps({"ownmect_s2": entry}, indent=1))

# the same tensors, names and types as Zyphra's file, and different weights
import gguf as g  # noqa: E402
new, old = ({t.name: t for t in g.GGUFReader(p).tensors} for p in (gguf, ROOT / "models/zonos3-mini/gguf/spk-encoder.gguf"))
assert [(n, list(t.shape), t.tensor_type) for n, t in new.items()] == [(n, list(t.shape), t.tensor_type) for n, t in old.items()]
changed = sum(not np.array_equal(new[n].data, old[n].data) for n in new)
print("same layout,", changed, "of", len(new), "tensors changed,", gguf.stat().st_size, "bytes")
assert changed > len(new) // 2
