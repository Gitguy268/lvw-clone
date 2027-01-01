"""ZONOS3-Mini's speaker encoder (MECT-B2, ownmect_s2), as a differentiable loss model and for the robust clone mode.

Its code comes from a ZONOS3-Mini checkout: upstream/ZONOS3-Mini, or the folder in ZONOS3_DIR.
"""
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ZONOS = Path(os.environ.get("ZONOS3_DIR", ROOT / "upstream/ZONOS3-Mini"))
sys.path.insert(0, str(ZONOS / "model/src"))
CKPT = ROOT / "models/zonos3-mini/speaker_encoders/ownmect_s2/ckpt_0037.pth"


def load_mect(device="cpu", registry=None):
    """Zyphra's encoder, or the one a registry file names. Weights that are not here come from Hugging Face."""
    from zonos3.models.mect_speaker import MECTFbankSpeakerEmbedding
    reg = json.loads(Path(registry or ZONOS / "model/src/zonos3/registries/speaker_encoder_registry.json").read_text())
    entry = dict(reg["ownmect_s2"], codec="ownmect_s2")
    if not registry and CKPT.is_file():
        entry["checkpoint"] = str(CKPT)
    return MECTFbankSpeakerEmbedding(entry, device=device)


def embed_batch(mect, wav16):
    """(B, T) 16 kHz float waveforms -> (B, 192) embeddings, gradients flow to wav16."""
    out = []
    for w in wav16:
        feats = mect.fbank(w.float())[None].transpose(1, 2)
        feats = feats - feats.mean(-1, keepdim=True)  # VPR's CMN, but outside its no_grad
        v = mect.model
        out.append(v.linear(v.bn(v.encoding_layers(v.feature_extractor(feats)))))
    return torch.cat(out).float()
