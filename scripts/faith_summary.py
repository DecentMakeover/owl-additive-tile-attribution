#!/usr/bin/env python3
"""Table 2 and the log-risk comparison from results/faith_eval.jsonl. Writes results/faith_summary.json."""
import json, os
import numpy as np

R = os.environ.get("OWL_ROOT", ".")
M = os.path.join(R, "models/linear_cox_uni2h_v2_bg095")
rows = [json.loads(l) for l in open(os.path.join(R, "results/faith_eval.jsonl"))]
lin = np.load(os.path.join(M, "linear_cox.npz"))
hi, lo = json.load(open(os.path.join(M, "owl_config.json")))["risk_years"]
sd_years = json.load(open(os.path.join(R, "results/faith_eval_zstats.json")))["sd"]
to_risk = lambda y: np.interp(y, lin["years_grid"][::-1], lin["risk_grid"][::-1])
x = np.r_[0, np.array([1, 2, 4, 8, 16, 32, 64.0]) / 100]
auc = lambda v: float(np.sum((x[1:] - x[:-1]) * (np.r_[0, v][1:] + np.r_[0, v][:-1]) / 2) / (x[-1] - x[0]))
years = np.array([r["base_years"] for r in rows])
sd_risk = float(to_risk(years).std(ddof=1))
group = np.array(["high" if y < hi else "low" if y > lo else "medium" for y in years])


def gap(r, name, space):
    b = r["base_years"]
    f = (lambda ys: np.abs(np.array(ys) - b) / sd_years) if space == "years" else (lambda ys: np.abs(to_risk(np.array(ys)) - to_risk(b)) / sd_risk)
    seeds = [k for k in r["years"] if k.startswith("seed")]
    return auc(f(r["years"][name])) - auc(np.mean([f(r["years"][s]) for s in seeds], axis=0))


def ci(v, seed=0, n=2000):  # the notebook's bootstrap
    p = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    return [float(q) for q in np.percentile(v[p].mean(1), [2.5, 97.5])]


out = {"n": len(rows)}
for space in ("years", "logrisk"):
    g = {m: np.array([gap(r, m, space) for r in rows]) for m in ("sparse", "hybrid8", "hybrid32", "hybrid128", "flip32")}
    g["group_rule"] = np.where(group == "high", g["hybrid32"], g["flip32"])
    g["medium_with_high"] = np.where(group == "low", g["flip32"], g["hybrid32"])
    out[space] = {k: {"mean": float(v.mean()), "ci95": ci(v)} for k, v in g.items()}
    out[space]["group_rule_later_slides"] = {"mean": float(g["group_rule"][24:].mean()), "ci95": ci(g["group_rule"][24:])}
json.dump(out, open(os.path.join(R, "results/faith_summary.json"), "w"), indent=1)
print(json.dumps({s: {k: round(v["mean"], 3) for k, v in out[s].items()} for s in ("years", "logrisk")}))
