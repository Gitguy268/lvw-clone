"""Assemble the Hugging Face folder (out/normal) from a trained cleaner.

usage: export.py --model runs/r1/best --out out/normal
Weights + config, the standalone RE-USE Lite inference code (inference.py, NVIDIA's models/*.py unchanged, the
pure-PyTorch Mamba), LICENSE (Apache-2.0), LICENSE-OpenMDW, NOTICE, the card (release/README.md), the eval results,
the training record, the before/after listening samples, and the v2 speaker encoders (scripts/export_encoder.py) in encoder/.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "models/re-use-lite-inworld"  # the published RE-USE-Lite-Inworld package: same architecture and code

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
if out.exists():
    shutil.rmtree(out, ignore_errors=True)
(out / "models").mkdir(parents=True)
(out / "reuse_lite").mkdir()
(out / "evaluation").mkdir()
(out / "training").mkdir()

for f in ("model.safetensors", "config.json"):
    shutil.copyfile(Path(a.model) / f, out / f)
for f in ("inference.py", "requirements.txt"):
    shutil.copyfile(PKG / f, out / f)
for f in os.listdir(PKG / "models"):
    if f.endswith(".py") and not f.startswith("._"):
        shutil.copyfile(PKG / "models" / f, out / "models" / f)
for f in ("__init__.py", "mamba_torch.py", "scan_metal.py"):
    shutil.copyfile(PKG / "reuse_lite" / f, out / "reuse_lite" / f)
for f in ("LICENSE", "LICENSE-OpenMDW", "NOTICE"):
    shutil.copyfile(ROOT / f, out / f)
shutil.copyfile(ROOT / "release/README.md", out / "README.md")
for f in sorted((ROOT / "results").glob("*.json")):
    if not f.name.startswith("._"):
        shutil.copyfile(f, out / "evaluation" / f.name)
shutil.copyfile(Path(a.model).parent / "validation.json", out / "training/validation.json")
shutil.copyfile(ROOT / "runs/r1/validation.json", out / "training/validation-r1.json")
shutil.copyfile(ROOT / "PROGRESS.md", out / "training/PROGRESS.md")
(out / "encoder").mkdir()
for f in ("lvw-clone-encoder.pth", "lvw-clone-encoder-registry.json", "lvw-clone-encoder-light.pth", "lvw-clone-encoder-light-registry.json", "lvw-clone-encoder-light.gguf"):
    shutil.copyfile(ROOT / "out/encoder" / f, out / "encoder" / f)
shutil.copyfile(ROOT / "runs/enc3/log.json", out / "training/encoder-log.json")
for f in ("train.py", "train_encoder.py", "encoder_data.py", "mect.py"):
    shutil.copyfile(ROOT / "lvw_clone" / f, out / "training" / f)
if (ROOT / "release/samples").is_dir():
    shutil.copytree(ROOT / "release/samples", out / "samples", ignore=shutil.ignore_patterns("._*"))
json.dump({"model": str(a.model)}, open(out / "training/export.json", "w"))
print("exported", out)
