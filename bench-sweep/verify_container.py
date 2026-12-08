"""Check that a lossless GGUF/MLX container repo holds exactly the tensors of its base checkpoint.

usage: verify_container.py CONTAINER_REPO BASE_REPO  -> prints one JSON line
For every parameters.json in the container: find the base file whose LFS sha256 equals source_sha256, load it,
and compare each tensor's raw bytes with the container's (weights.gguf or weights.safetensors). Nothing is trusted
from the container's own hashes.
"""
import hashlib, json, struct, sys
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

cont, base = sys.argv[1:3]
api = HfApi()
ci, bi = api.model_info(cont, files_metadata=True), api.model_info(base, files_metadata=True)
by_sha = {s.lfs.sha256: s.rfilename for s in bi.siblings if s.lfs}


def st_raw(path):
    """safetensors -> {name: raw bytes} without converting dtypes."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        data = f.read()
    return {k: data[v["data_offsets"][0]:v["data_offsets"][1]] for k, v in head.items() if k != "__metadata__"}


def pt_raw(path, group):
    import torch
    saved = torch.load(path, weights_only=True, map_location="cpu")
    t = saved[group] if group else saved
    return {k: v.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes() for k, v in t.items()}


def gguf_raw(path):
    import gguf
    return {t.name: np.ascontiguousarray(t.data).tobytes() for t in gguf.GGUFReader(path).tensors}


out = {"container": cont, "commit": ci.sha, "base": base, "base_commit": bi.sha, "groups": []}
ok = True
for s in ci.siblings:
    if not s.rfilename.endswith("parameters.json"):
        continue
    d = s.rfilename.rsplit("/", 1)[0]
    man = json.load(open(hf_hub_download(cont, s.rfilename, revision=ci.sha)))
    src = by_sha.get(man["source_sha256"])
    g = {"dir": d, "source": src, "tensors": len(man["tensors"])}
    if not src:
        g["error"] = "no base file with source_sha256"; ok = False; out["groups"].append(g); continue
    sp = hf_hub_download(base, src, revision=bi.sha)
    ref = pt_raw(sp, man.get("group")) if src.endswith((".pt", ".pth", ".bin")) else st_raw(sp)
    wf = next(x.rfilename for x in ci.siblings if x.rfilename.startswith(d + "/weights."))
    got = gguf_raw(hf_hub_download(cont, wf, revision=ci.sha)) if wf.endswith(".gguf") else st_raw(hf_hub_download(cont, wf, revision=ci.sha))
    same = sum(1 for k in ref if k in got and got[k] == ref[k])
    g.update(file=wf, base_tensors=len(ref), container_tensors=len(got), identical=same,
             missing=[k for k in ref if k not in got][:5], differ=[k for k in ref if k in got and got[k] != ref[k]][:5])
    ok &= same == len(ref) == len(got)
    out["groups"].append(g)
out["identical"] = ok and bool(out["groups"])
print(json.dumps(out))
