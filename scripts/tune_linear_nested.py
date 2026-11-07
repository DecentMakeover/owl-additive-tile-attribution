#!/usr/bin/env python3
"""Extended linear-Cox grid + nested CV (honest estimate of the tuned model) on filtered UNI2-h mean features."""
import json, os, sys
import numpy as np
from lifelines.utils import concordance_index
R = __import__("os").environ.get("OWL_ROOT", "."); sys.path.insert(0, os.path.join(R, "scripts"))
os.environ.setdefault("OWL_BG_T", "0.95")
import paper_analysis as pa
from tune_models import fit_linear

cases, bags, _, t, e = pa.load()
X = np.stack([b.astype(np.float32).mean(0) for b in bags]); del bags
grid = [(k, p) for k in (64, 96, 128, 192) for p in (0.3, 1.0, 3.0)]  # nested grid (inner train sets ~270 slides)

def cv_score(Xa, ta, ea, k, p, seeds=(0,), nf=5):
    out = []
    for s in seeds:
        f = pa.folds(ea, nf, s)
        for j in range(nf):
            tr, te = np.nonzero(f != j)[0], np.nonzero(f == j)[0]
            out.append(concordance_index(ta[te], -fit_linear(Xa[tr], ta[tr], ea[tr], k, p)(Xa[te]), ea[te]))
    return out

res = {k: tuple(v) for k, v in json.load(open(os.path.join(R, "results/tune_grid_wide.json"))).items()} if os.path.exists(os.path.join(R, "results/tune_grid_wide.json")) else {}

# nested: outer 5x5 folds; inner 3-fold CV on the training part picks (k, pen) from the full grid
outer = []
for rep in range(5):
    f = pa.folds(e, 5, rep)
    for j in range(5):
        tr, te = np.nonzero(f != j)[0], np.nonzero(f == j)[0]
        best = max(grid, key=lambda kp: np.mean(cv_score(X[tr], t[tr], e[tr], kp[0], kp[1], seeds=(100 + rep,), nf=3)))
        outer.append((concordance_index(t[te], -fit_linear(X[tr], t[tr], e[tr], *best)(X[te]), e[te]), best))
    print(json.dumps({"nested_rep": rep, "picked": [b for _, b in outer[-5:]]}), flush=True)
nested = [c for c, _ in outer]
best_cfg = max(res, key=lambda k: res[k][0]) if res else None
json.dump({"grid": res, "nested_c_mean": float(np.mean(nested)), "nested_c_sd": float(np.std(nested)),
           "nested_picks": [list(b) for _, b in outer]}, open(os.path.join(R, "results/tune_linear_nested.json"), "w"), indent=1)
print(json.dumps({"result": "tune_linear_nested", "best_grid": best_cfg, "best_grid_c": res.get(best_cfg), "nested_c_mean": round(float(np.mean(nested)), 4), "nested_c_sd": round(float(np.std(nested)), 4)}))
