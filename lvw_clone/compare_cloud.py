"""Cloud encoders enc4a and enc4b against enc3 on both development sets: the rule of PROGRESS.md, 2027-01-01 15:20."""
import json

import numpy as np

from .eval_clone import ROOT
from .eval_voices import interval

SETS, CONDS = ("dev-room", "libritts-other"), ("old-noisy", "old-reuse", "old-clean", *(f"{c}{t}" for c in ("new-noisy", "half-noisy", "fuse-old") for t in ("", "@4a", "@4b")))
who = [f"{s}/{json.loads(l)['speaker']}" for s in SETS for l in open(ROOT / f"evalset/{s}/items.jsonl")]
r = {c: [json.loads((ROOT / f"evalset/{s}/scores-cloud/{c}.json").read_text()) for s in SETS] for c in CONDS}
r = {c: {k: np.concatenate([np.array(x[k]) for x in v], 1) for k in ("sim", "wer", "dnsmos")} for c, v in r.items()}
assert all(v.shape == (3, len(who)) for s in r.values() for v in s.values())
out = dict(clips=len(who), speakers=len(set(who)), means={c: {k: round(float(v.mean()), 4) for k, v in s.items()} | dict(empty=int((s["sim"] == 0).sum())) for c, s in r.items()}, against_enc3={})
for c in ("half-noisy", "fuse-old"):
    for t in ("@4a", "@4b"):
        sim, wer = (interval(r[c + t][k], r[c][k], who) for k in ("sim", "wer"))
        out["against_enc3"][c + t] = dict(sim=sim, wer=wer, wins=sim[1] > 0 and wer[0] <= .003)
(ROOT / "results/cloud-encoders.json").write_text(json.dumps(out, indent=1))
for c, v in (out["means"] | out["against_enc3"]).items():
    print(f"{c:14}", v)
