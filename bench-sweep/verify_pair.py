"""Compare the tensors of one container file with its base checkpoint file, numerically.

usage: verify_pair.py CONTAINER_REPO CONTAINER_FILE BASE_REPO BASE_FILE -> one JSON line
Files may be .gguf, .safetensors or a .json checkpoint (lists of numbers). Tensors are matched by name (a JSON
checkpoint's numeric lists by key); reports max |difference| and whether every value is bit-identical in float64.
"""
import json, sys
import numpy as np
from huggingface_hub import HfApi, hf_hub_download

cr, cf, br, bf = sys.argv[1:5]
api = HfApi()
cs, bs = api.model_info(cr).sha, api.model_info(br).sha


def load(repo, f, sha):
    p = hf_hub_download(repo, f, revision=sha)
    if f.endswith(".gguf"):
        import gguf
        return {t.name: np.array(t.data, dtype=np.float64) for t in gguf.GGUFReader(p).tensors}
    if f.endswith(".json"):
        d = json.load(open(p))
        return {k: np.array(v, dtype=np.float64) for k, v in d.items()
                if isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v)}
    from safetensors.torch import load_file
    return {k: v.double().numpy() for k, v in load_file(p).items()}


c, b = load(cr, cf, cs), load(br, bf, bs)
rows, layout = {}, {}
for k, v in b.items():
    if k not in c:
        rows[k] = "missing"; continue
    w = c[k]
    if w.size != v.size:
        rows[k] = "size"; continue
    d = float(np.abs(w.reshape(-1) - v.reshape(-1)).max())
    if d > 0 and v.ndim > 1:  # same values in another axis order (MLX keeps convolutions channels-last)
        import itertools
        for perm in itertools.permutations(range(v.ndim)):
            t = np.transpose(v, perm)
            if t.size == w.size:
                d2 = float(np.abs(t.reshape(-1) - w.reshape(-1)).max())
                if d2 < d:
                    d, layout[k] = d2, perm
    rows[k] = d
nums = [x for x in rows.values() if isinstance(x, float)]
out = dict(container=cr, file=cf, commit=cs, base=br, base_file=bf, base_commit=bs, tensors=len(b),
           matched=len(nums), max_abs_diff=max(nums) if nums else None,
           identical=len(nums) == len(b) and max(nums) == 0.0, problems={k: v for k, v in rows.items() if isinstance(v, str)},
           transposed={k: list(v) for k, v in layout.items()})
print(json.dumps(out))
