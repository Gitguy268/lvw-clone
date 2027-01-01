"""Apply the v2 gate of PROGRESS.md to the scored parts and write results/encoder-v2.json.

    python -m lvw_clone.encoder_gate --tag enc2
"""
import argparse
import json

import numpy as np

from .eval_clone import ROOT, bootstrap

CLEANERS = ("lvw", "reuse", "isolator")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    tag = ap.parse_args().tag
    sets, out = {}, {}
    for s in ("libritts-other", "libritts-musan", "libritts-musan-harsh"):
        parts = {p.stem.rsplit("-", 1)[1]: json.loads(p.read_text())
                 for p in (ROOT / "results/parts").glob(f"{s}-embedding-{tag}-*.json") if not p.name.startswith("._")}
        v1 = ROOT / f"results/parts/{s}-embedding-r2-lvw.json"  # the December cleaner keeps its own tag
        if v1.exists():
            parts["lvw"] = json.loads(v1.read_text())
        ids = parts["noisy"]["ids"]
        assert all(p["ids"] == ids for p in parts.values()), s
        sets[s] = parts
        kinds = {}
        for line in open(ROOT / "evalset" / s / "items.jsonl"):
            it = json.loads(line)
            kinds.setdefault(it.get("kind", "all"), []).append(ids.index(it["id"]))
        mean = lambda ix: {c: {k: round(float(np.mean([p[k][i] for i in ix])), 4) for k in ("sim", "wer", "dnsmos", "ref_sim")} for c, p in parts.items()}
        out[s] = dict(n=len(ids), means=mean(range(len(ids))), kinds={k: dict(n=len(ix), means=mean(ix)) for k, ix in kinds.items() if len(kinds) > 1},
                      empty={c: p["empty"] for c, p in parts.items() if p["empty"]},
                      interval={f"{a}-{b} {k}": bootstrap(parts[a][k], parts[b][k]) for k in ("sim", "wer")
                                for a, b in [("enc", c) for c in parts if c not in ("enc", "clean_enc")] + [("clean_enc", "clean")]})
    m = {s: o["means"] for s, o in out.items()}
    new = m["libritts-other"]
    gate = dict(
        E1=out["libritts-other"]["interval"]["enc-noisy sim"][0] > 0,
        E2=m["libritts-musan-harsh"]["enc"]["sim"] > m["libritts-musan-harsh"]["noisy"]["sim"]
        and m["libritts-musan"]["enc"]["sim"] >= m["libritts-musan"]["noisy"]["sim"] - .002,
        E3=new["enc"]["wer"] <= new["noisy"]["wer"] + .005,
        E4=new["clean_enc"]["sim"] >= .99 * new["clean"]["sim"] and new["clean_enc"]["wer"] <= new["clean"]["wer"] + .005,
        E5=all(new["enc"]["sim"] >= new[c]["sim"] for c in CLEANERS))
    (ROOT / "results/encoder-v2.json").write_text(json.dumps(dict(gate=gate, publish=gate["E1"] and gate["E4"], sets=out), indent=1))
    for s, o in out.items():
        print(s, o["n"])
        for c, v in o["means"].items():
            print(f"  {c:10}", v)
        for k, v in o["interval"].items():
            print("   ", k, [round(x, 4) for x in v])
    print(gate)


if __name__ == "__main__":
    main()
