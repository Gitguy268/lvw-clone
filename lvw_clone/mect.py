"""Frozen ZONOS3-Mini speaker encoder (MECT-B2, ownmect_s2) as a differentiable loss model."""
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "upstream/ZONOS3-Mini/model/src"))
CKPT = ROOT / "models/zonos3-mini/speaker_encoders/ownmect_s2/ckpt_0037.pth"


def load_mect(device="cpu"):
    from zonos3.models.mect_speaker import MECTFbankSpeakerEmbedding
    reg = json.loads((ROOT / "upstream/ZONOS3-Mini/model/src/zonos3/registries/speaker_encoder_registry.json").read_text())
    entry = dict(reg["ownmect_s2"], codec="ownmect_s2", checkpoint=str(CKPT))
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
