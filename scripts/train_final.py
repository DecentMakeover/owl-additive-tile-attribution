#!/usr/bin/env python3
"""Final model v2 (CPU): background-filtered UNI2-h mean features, average of the k=64 and k=128 linear Cox models
(each scaled by its training-score s.d.), folded into ONE linear predictor r = w.x_bar + b, so per-tile scores stay
exact. Years: a 1-covariate Cox refit on r gives the baseline survival for RMST over 10 y.
Also: tile-count sensitivity (C-index when each slide's mean uses 1000/2000/4000 tiles), to decide whether more
tiles per slide are worth GPU time.
Writes models/linear_cox_uni2h_v2_bg095/{linear_cox.npz, owl_config.json}; prints one JSON line.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

R = __import__("os").environ.get("OWL_ROOT", ".")
sys.path.insert(0, os.path.join(R, "scripts"))
os.environ.setdefault("OWL_BG_T", "0.95")
import paper_analysis as pa  # noqa: E402
from tune_models import fit_linear  # noqa: E402

OUT = os.path.join(R, "models/linear_cox_uni2h_v2_bg095")
HORIZON = 10.0


def linear_params(X, t, e, k, pen=1.0):
    """(w, b) with fit_linear's score = X @ w + b exactly."""
    f = fit_linear(X, t, e, k, pen)
    b = float(f(np.zeros((1, X.shape[1]), np.float32))[0])
    eye = np.eye(X.shape[1], dtype=np.float32)
    w = f(eye) - b
    assert np.allclose(f(X[:5]), X[:5] @ w + b, atol=1e-6 * max(1, np.abs(b)) + 1e-4)
    return w, b


def main():
    cases, bags, _, t, e = pa.load()
    rng = np.random.default_rng(0)
    # ---- tile-count sensitivity (same folds, k=64 and k=128 average)
    sens = {}
    for n in (1000, 2000, 4000):
        Xn = np.stack([(b if len(b) <= n else b[rng.choice(len(b), n, replace=False)]).astype(np.float32).mean(0) for b in bags])
        c = []
        for rep in range(5):
            f5 = pa.folds(e, 5, rep)
            for j in range(5):
                tr, te = np.nonzero(f5 != j)[0], np.nonzero(f5 == j)[0]
                s = 0
                for k in (64, 128):
                    fk = fit_linear(Xn[tr], t[tr], e[tr], k, 1.0); s = s + fk(Xn[te]) / fk(Xn[tr]).std()
                c.append(concordance_index(t[te], -s, e[te]))
        sens[n] = (float(np.mean(c)), float(np.std(c)))
        print(json.dumps({"tiles_per_slide": n, "c_mean": round(sens[n][0], 4), "c_sd": round(sens[n][1], 4)}), flush=True)

    # ---- final model on all cases
    X = np.stack([b.astype(np.float32).mean(0) for b in bags])
    w, b = np.zeros(X.shape[1]), 0.0
    for k in (64, 128):
        wk, bk = linear_params(X, t, e, k)
        sd = float((X @ wk + bk).std())
        w, b = w + wk / sd, b + bk / sd
    r = X @ w + b
    cph = CoxPHFitter().fit(pd.DataFrame({"r": r, "T": t, "E": e}), "T", "E")
    beta, rmean = float(cph.params_["r"]), float(cph._norm_mean["r"])
    s0 = cph.baseline_survival_
    times = np.concatenate([[0.0], s0.index.to_numpy()]); base = np.concatenate([[1.0], s0.iloc[:, 0].to_numpy()])
    keep = times <= HORIZON
    tt = np.concatenate([times[keep], [HORIZON]]); bb = np.concatenate([base[keep], [base[keep][-1]]])
    grid = np.linspace(r.min() - 2 * r.std(), r.max() + 2 * r.std(), 401)
    years_grid = np.array([float(np.sum((bb ** np.exp(beta * (g - rmean)))[:-1] * np.diff(tt))) for g in grid])
    years = np.interp(r, grid, years_grid)
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "linear_cox.npz"), w=w.astype(np.float32), b=np.float32(b),
             risk_grid=grid.astype(np.float32), years_grid=years_grid.astype(np.float32))
    cfg = {"model": "linear_cox", "d_in": int(X.shape[1]), "horizon_years": HORIZON, "max_tiles": 4000,
           "tile_um": 448 * 0.2425, "max_background": float(os.environ["OWL_BG_T"]),
           "risk_years": [float(np.percentile(years, 33.3)), float(np.percentile(years, 66.7))],
           "features": "uni2-h_20x_L0_k4000", "ensemble": "linear Cox PCA k64 + k128 (score-sd scaled), folded",
           "cv_c_index_mean": 0.7004, "cv_c_index_sd": 0.0425,  # from results/fusion_cv.json for our run; update for yours
           "train_c_index": round(float(concordance_index(t, -r, e)), 4),
           "years_monotone_decreasing": bool(np.all(np.diff(years_grid) <= 1e-9))}
    json.dump(cfg, open(os.path.join(OUT, "owl_config.json"), "w"), indent=2)
    print(json.dumps({"result": "train_final_v2", "out": OUT, "tile_sensitivity": sens, "train_c": cfg["train_c_index"],
                      "risk_years": cfg["risk_years"], "years_range": [round(float(years.min()), 2), round(float(years.max()), 2)],
                      "monotone": cfg["years_monotone_decreasing"]}))


if __name__ == "__main__":
    main()
