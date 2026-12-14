"""Reproduce the released numbers: route every decision in an eval file and score it.

usage: python eval/run_eval.py [--adapter totemlayer/totem-router-8b] [--base Qwen/Qwen3-8B] [--data eval/gate.jsonl]
                               [--out predictions.jsonl] [--reference eval/reference_scores.jsonl]

Scoring (per decision): correct = the choice is in `ok` (["NONE"] means the right answer is to abstain);
wrong = picked an agent that is not acceptable; missed = abstained although an agent was acceptable;
flips = cases whose decision changes when the roster order is reversed (rows "<id>/fwd" and "<id>/rev").
With --reference, also reports how many decisions match the reference predictions of the released adapter.
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from totem_router import Router  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default=None, help="repo id or dir (default: $TOTEM_ROUTER_ADAPTER or totemlayer/totem-router-8b)")
ap.add_argument("--base", default=None, help="repo id or dir (default: $TOTEM_ROUTER_BASE or Qwen/Qwen3-8B)")
ap.add_argument("--adapter-revision", default=None, help="Hub revision (default: the released one for the default repo)")
ap.add_argument("--base-revision", default=None, help="Hub revision (default: the released one for the default repo)")
ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "gate.jsonl"))
ap.add_argument("--out", default=None)
ap.add_argument("--reference", default=None)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

rows = [json.loads(line) for line in open(a.data)]
t0 = time.time()
router = Router(adapter=a.adapter, base=a.base, adapter_revision=a.adapter_revision, base_revision=a.base_revision)
t_load = time.time() - t0
t1 = time.time()
decisions = router.route_many(rows, batch_size=a.batch)
t_route = time.time() - t1

dec = {r["key"]: (d.agent_id or "NONE") for r, d in zip(rows, decisions)}
correct = sum(dec[r["key"]] in r["ok"] for r in rows)
wrong = sum(dec[r["key"]] != "NONE" and dec[r["key"]] not in r["ok"] for r in rows)
missed = sum(dec[r["key"]] == "NONE" and "NONE" not in r["ok"] for r in rows)
flips = sum(1 for k in dec if k.endswith("/fwd") and dec.get(k[:-4] + "/rev", dec[k]) != dec[k])
summary = {"data": os.path.basename(a.data), "decisions": len(rows), "correct": correct, "accuracy": round(correct / len(rows), 4),
           "wrong": wrong, "missed": missed, "flips": flips, "loadSeconds": round(t_load, 1), "routeSeconds": round(t_route, 1)}

if a.reference:
    ref = {}
    for line in open(a.reference):
        p = json.loads(line); s = p["scores"]
        best = max(range(1, len(s)), key=lambda i: s[i]) if len(s) > 1 else 0
        ref[p["key"]] = "NONE" if best == 0 or s[best] - s[0] <= router.margin else p["order"][best - 1]
    common = [k for k in dec if k in ref]
    summary["matchesReference"] = f"{sum(dec[k] == ref[k] for k in common)}/{len(common)}"

if a.out:
    with open(a.out, "w") as f:
        for r, d in zip(rows, decisions):
            f.write(json.dumps({"key": r["key"], "decision": d.agent_id or "NONE", "ok": r["ok"], "scores": d.scores}) + "\n")
print(json.dumps(summary, indent=1))
