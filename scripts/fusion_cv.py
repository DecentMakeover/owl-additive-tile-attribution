#!/usr/bin/env python3
"""UNI2-h + Virchow2 fusion CV on the same (background-filtered) tiles. CPU; same 5x5 folds as paper_analysis.

Configs: each encoder alone (linear Cox, PCA k), early fusion (concatenated per-block z-scored means -> PCA k -> Cox),
late fusion (mean of the two encoders' risks; per-tile attribution stays exact because the tiles are identical).
Writes results/fusion_cv.json; prints one JSON line per config and a summary.
"""
import json
import os
import sys

import numpy as np
from lifelines.utils import concordance_index

R = __import__("os").environ.get("OWL_ROOT", ".")
sys.path.insert(0, os.path.join(R, "scripts"))
os.environ.setdefault("OWL_BG_T", "0.95")
import paper_analysis as pa  # noqa: E402
from tune_models import fit_linear  # noqa: E402

BG_T = float(os.environ["OWL_BG_T"])
ENC = {"uni2h": "uni2-h_20x_L0_k4000", "virchow2": "virchow2_20x_L0_k4000"}


def load_means():
    import csv
    lab = {r["case_id"].removesuffix(".tif"): (float(r["follow_up_years"]), int(r["event"]))
           for r in csv.DictReader(open(os.path.join(R, "data/raw/labels/training_labels.csv")))}
    cases = sorted(lab)
    means = {k: [] for k in ENC}
    mismatched = 0
    for c in cases:
        keep = np.load(os.path.join(R, "data/derived/tile_bg", f"{c}.npy")).astype(np.float32) <= BG_T
        ref = None
        for k, d in ENC.items():
            z = np.load(os.path.join(R, "data/derived/features", d, f"{c}.npz"))
            if ref is None:
                ref = z["coords"]
            elif not np.array_equal(ref, z["coords"]):
                mismatched += 1
            f = z["feats"].astype(np.float32)
            means[k].append((f[keep] if keep.any() else f).mean(0))
    t = np.array([lab[c][0] for c in cases]); e = np.array([lab[c][1] for c in cases])
    return {k: np.stack(v) for k, v in means.items()}, t, e, mismatched


def cv(pred_fn, e, t):
    out = []
    for rep in range(5):
        f = pa.folds(e, 5, rep)
        for j in range(5):
            tr, te = np.nonzero(f != j)[0], np.nonzero(f == j)[0]
            out.append(concordance_index(t[te], -pred_fn(tr, te), e[te]))
    return float(np.mean(out)), float(np.std(out))


def zs(X, tr):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    return (X - mu) / sd


def main():
    M, t, e, mism = load_means()
    print(json.dumps({"coords_mismatched_cases": mism}), flush=True)
    U, V = M["uni2h"], M["virchow2"]
    res = {}

    def run(name, fn):
        m, s = cv(fn, e, t); res[name] = {"c_mean": m, "c_sd": s}
        print(json.dumps({"cfg": name, "c_mean": round(m, 4), "c_sd": round(s, 4)}), flush=True)

    for k in (64, 128):
        run(f"uni2h_k{k}", lambda tr, te, k=k: fit_linear(U[tr], t[tr], e[tr], k, 1.0)(U[te]))
        run(f"virchow2_k{k}", lambda tr, te, k=k: fit_linear(V[tr], t[tr], e[tr], k, 1.0)(V[te]))
    def avg_k(X):
        def fn(tr, te):
            fs = [fit_linear(X[tr], t[tr], e[tr], k, 1.0) for k in (64, 128)]
            return sum(f(X[te]) / f(X[tr]).std() for f in fs)
        return fn
    run("uni2h_avg_k64_k128", avg_k(U))
    run("virchow2_avg_k64_k128", avg_k(V))
    for k in (128, 192, 256):
        run(f"early_concat_k{k}", lambda tr, te, k=k: (lambda C: fit_linear(C[tr], t[tr], e[tr], k, 1.0)(C[te]))(
            np.hstack([zs(U, tr), zs(V, tr)])))
    for ku, kv in ((128, 64), (128, 128), (64, 64)):
        def late(tr, te, ku=ku, kv=kv):
            ru = fit_linear(U[tr], t[tr], e[tr], ku, 1.0); rv = fit_linear(V[tr], t[tr], e[tr], kv, 1.0)
            su, sv = ru(U[tr]).std(), rv(V[tr]).std()  # equalise scales on the training fold
            return ru(U[te]) / su + rv(V[te]) / sv
        run(f"late_u{ku}_v{kv}", late)
    json.dump(res, open(os.path.join(R, "results/fusion_cv.json"), "w"), indent=1)
    best = max(res, key=lambda k: res[k]["c_mean"])
    print(json.dumps({"result": "fusion_cv", "best": best, **res[best]}))


if __name__ == "__main__":
    main()
