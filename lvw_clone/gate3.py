"""Apply gate 3 of PROGRESS.md to evalset/gate-other and write results/gate3.json.

    python -m lvw_clone.gate3 [scores-cloud]    the same clones scored on Modal -> results/gate3-cloud.json
"""
import json
import sys

import numpy as np

from .eval_clone import ROOT
from .eval_voices import interval

CONDS = ("old-noisy", "old-v1", "old-reuse", "fuse-old", "half-noisy", "old-clean", "fuse-old-clean", "half-clean")


def main(scores="scores"):
    es = ROOT / "evalset/gate-other"
    items = [json.loads(l) for l in open(es / "items.jsonl")]
    who, kind = [i["speaker"] for i in items], np.array([i["kind"] for i in items])
    r = {c: {k: np.array(v) for k, v in json.loads((es / f"{scores}/{c}.json").read_text()).items()} for c in CONDS}
    assert all(v.shape == (3, len(items)) for s in r.values() for v in s.values())
    m = {c: {k: round(float(v.mean()), 4) for k, v in s.items()} | dict(empty=int((s["sim"] == 0).sum())) for c, s in r.items()}
    ci = {f"{a} - {b} {k}": interval(r[a][k], r[b][k], who) for k in ("sim", "wer") for a, b in (
        ("fuse-old", "old-noisy"), ("fuse-old", "old-reuse"), ("fuse-old", "old-v1"), ("half-noisy", "old-noisy"), ("half-noisy", "old-reuse"),
        ("old-reuse", "old-noisy"), ("fuse-old-clean", "old-clean"), ("half-clean", "old-clean"))}

    def three(c, clean):
        return (ci[f"{c} - old-noisy sim"][1] > 0, m[c]["wer"] <= m["old-noisy"]["wer"] + .005,
                m[clean]["sim"] >= .99 * m["old-clean"]["sim"] and m[clean]["wer"] <= m["old-clean"]["wer"] + .005)

    gate = dict(zip(("F1", "F2", "F3"), three("fuse-old", "fuse-old-clean")))
    gate["F4"] = m["fuse-old"]["sim"] >= max(m["old-reuse"]["sim"], m["old-v1"]["sim"])
    gate |= dict(zip(("L1", "L2", "L3"), three("half-noisy", "half-clean")))
    gate = {k: bool(v) for k, v in gate.items()}
    kinds = {q: {c: {k: round(float(v[:, kind == q].mean()), 4) for k, v in s.items()} for c, s in r.items()} for q in sorted(set(kind))}
    (ROOT / f"results/gate3{scores[6:]}.json").write_text(json.dumps(dict(gate=gate, clips=len(items), speakers=len(set(who)), clones_per_clip=3, means=m, intervals=ci,
                                                            kinds=kinds, per_clip={c: {k: v.round(4).tolist() for k, v in s.items()} for c, s in r.items()},
                                                            items=[{k: i[k] for k in ("id", "speaker", "kind", "snr", "noise", "room")} for i in items]), indent=1))
    for c, v in m.items():
        print(f"{c:15}", v)
    for k, v in ci.items():
        print("  ", k, v)
    for q, v in kinds.items():
        print("  ", q, {c: s["sim"] for c, s in v.items()})
    print(gate)


if __name__ == "__main__":
    main(*sys.argv[1:])
