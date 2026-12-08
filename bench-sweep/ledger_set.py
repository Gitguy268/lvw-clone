"""ledger_set.py REPO_ID key=value ... : update one ledger item and write ledger.json at once (crash-safe)."""
import json, sys, os
L = json.load(open("ledger.json"))
rid = sys.argv[1] if "/" in sys.argv[1] else "Lucasgitguy-co/" + sys.argv[1]
item = next(i for i in L["items"] if i["id"] == rid)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    try: v = json.loads(v)
    except Exception: pass
    item[k] = v
json.dump(L, open("ledger.json.tmp", "w"), indent=1); os.replace("ledger.json.tmp", "ledger.json")
print(rid, {k: item[k] for k in ("status", "kind") if k in item})
