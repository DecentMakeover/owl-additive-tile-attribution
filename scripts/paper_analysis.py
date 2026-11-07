#!/usr/bin/env python3
"""Evidence for the CVPath paper, from stored UNI2-h features (CPU only).

Outputs (results/paper/):
  cv.json            repeated 5-fold CV of the linear Cox (same recipe as the submission): C-index per fold, OOF risks
  km.pdf/png         Kaplan-Meier by OOF risk tertile (repeat 0) + log-rank p
  deletion.json/pdf  faithfulness: held-out risk change and C-index after removing top-attributed / random /
                     bottom-attributed tiles (fold models, repeat 0)
  prototypes.json/pdf  hypothesis-free tile clusters (k-means on tile embeddings), ranked by mean contribution
  examples/          per-case heatmap + top/bottom tiles for 2 illustrative held-out cases
Prints one JSON summary line.
"""
import csv
import json
import os
import sys

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import concordance_index

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = __import__("os").environ.get("OWL_ROOT", ".")
FEAT = os.path.join(R, "data/derived/features/uni2-h_20x_L0_k4000")
BG_T = float(os.environ.get("OWL_BG_T", "0.95"))  # drop tiles whose background fraction exceeds this (1.0 = no filter)
OUT = os.path.join(R, "results/paper" if BG_T >= 1.0 else f"results/paper_bg{BG_T:g}")
K_PCA, PEN = 64, 1.0
rng = np.random.default_rng(0)


def load():
    labels = {}
    for r in csv.DictReader(open(os.path.join(R, "data/raw/labels/training_labels.csv"))):
        labels[r["case_id"].removesuffix(".tif")] = (float(r["follow_up_years"]), int(r["event"]))
    cases = sorted(c for c in labels if os.path.exists(os.path.join(FEAT, f"{c}.npz")))
    bags, coords = [], []
    for c in cases:
        d = np.load(os.path.join(FEAT, f"{c}.npz"))
        keep = np.ones(len(d["coords"]), bool)
        bgp = os.path.join(R, "data/derived/tile_bg", f"{c}.npy")
        if BG_T < 1.0 and os.path.exists(bgp):
            keep = np.load(bgp).astype(np.float32) <= BG_T
            if not keep.any():
                keep[:] = True
        bags.append(d["feats"][keep])
        coords.append(d["coords"][keep])
    t = np.array([labels[c][0] for c in cases]); e = np.array([labels[c][1] for c in cases])
    return cases, bags, coords, t, e


def folds(e, k, seed):
    g = np.random.default_rng(seed); f = np.empty(len(e), int)
    for cls in (0, 1):
        idx = g.permutation(np.nonzero(e == cls)[0]); f[idx] = np.arange(len(idx)) % k
    return f


def fit_linear(X, t, e):
    """Returns (w, b) with log partial hazard = X @ w + b (lifelines centring folded into b)."""
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    comp = np.linalg.svd(Z, full_matrices=False)[2][:K_PCA].T
    P = Z @ comp
    cols = [f"p{i}" for i in range(K_PCA)]
    cph = CoxPHFitter(penalizer=PEN).fit(pd.DataFrame(P, columns=cols).assign(T=t, E=e), "T", "E")
    beta = cph.params_[cols].to_numpy()
    w = (comp @ beta) / sd
    b = float(-(mu / sd) @ (comp @ beta) - cph._norm_mean[cols].to_numpy() @ beta)
    return w, b


def main():
    os.makedirs(os.path.join(OUT, "examples"), exist_ok=True)
    cases, bags, coords, t, e = load()
    X = np.stack([b.astype(np.float32).mean(0) for b in bags])
    n = len(cases)

    # ---- repeated CV + per-fold models (repeat 0 kept for deletion/examples)
    cidx, oof_all, fold_models = [], [], {}
    for rep in range(5):
        f = folds(e, 5, rep); oof = np.zeros(n)
        for k in range(5):
            tr, te = np.nonzero(f != k)[0], np.nonzero(f == k)[0]
            w, b = fit_linear(X[tr], t[tr], e[tr])
            oof[te] = X[te] @ w + b
            cidx.append(concordance_index(t[te], -oof[te], e[te]))
            if rep == 0:
                for i in te:
                    fold_models[i] = (w, b)
        oof_all.append(oof)
    cv = {"c_index_mean": float(np.mean(cidx)), "c_index_sd": float(np.std(cidx)), "n_folds": len(cidx),
          "c_index_pooled_rep0": float(concordance_index(t, -oof_all[0], e))}
    json.dump({**cv, "fold_c_index": cidx, "cases": cases, "oof_rep0": oof_all[0].tolist()}, open(os.path.join(OUT, "cv.json"), "w"))

    # ---- KM by OOF tertile (repeat 0)
    r0 = oof_all[0]; q = np.quantile(r0, [1 / 3, 2 / 3])
    grp = np.where(r0 <= q[0], "low", np.where(r0 <= q[1], "medium", "high"))
    lr = multivariate_logrank_test(t, grp, e)
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for g, col in (("low", "#2b8cbe"), ("medium", "#999999"), ("high", "#d7301f")):
        m = grp == g
        KaplanMeierFitter().fit(t[m], e[m], label=f"{g} (n={m.sum()}, events={e[m].sum()})").plot_survival_function(ax=ax, ci_show=False, color=col)
    ax.set_xlabel("years"); ax.set_ylabel("BCR-free probability"); ax.set_xlim(0, 15); ax.set_ylim(0.3, 1.01)
    ax.set_title(f"Held-out risk tertiles (log-rank p={lr.p_value:.1e})", fontsize=8); ax.legend(fontsize=6, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "km.pdf")); fig.savefig(os.path.join(OUT, "km.png"), dpi=200); plt.close(fig)
    km = {"logrank_p": float(lr.p_value), "events_by_group": {g: int(e[grp == g].sum()) for g in ("low", "medium", "high")}}

    # ---- deletion faithfulness on held-out cases (fold models, repeat 0)
    fracs = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    res = {m: {"delta_risk": [], "c_index": []} for m in ("top", "random", "bottom")}
    base = np.zeros(n)
    scores = []
    for i in range(n):
        w, b = fold_models[i]
        s = bags[i].astype(np.float32) @ w + b
        scores.append(s); base[i] = s.mean()
    for m in res:
        for fr in fracs:
            risk = np.zeros(n)
            for i in range(n):
                s = scores[i]; kdel = int(round(fr * len(s)))
                if kdel == 0:
                    risk[i] = s.mean(); continue
                if m == "top":
                    keep = np.argsort(s)[:-kdel]
                elif m == "bottom":
                    keep = np.argsort(s)[kdel:]
                else:
                    keep = rng.permutation(len(s))[kdel:]
                risk[i] = s[keep].mean()
            res[m]["delta_risk"].append(float(np.mean(risk - base)))
            res[m]["c_index"].append(float(concordance_index(t, -risk, e)))
    json.dump({"fractions": fracs, **res}, open(os.path.join(OUT, "deletion.json"), "w"), indent=1)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.3))
    for m, col in (("top", "#d7301f"), ("random", "#777777"), ("bottom", "#2b8cbe")):
        axs[0].plot([100 * f for f in fracs], res[m]["delta_risk"], "o-", ms=3, color=col, label=f"remove {m}-attributed")
        axs[1].plot([100 * f for f in fracs], res[m]["c_index"], "o-", ms=3, color=col, label=f"remove {m}-attributed")
    axs[0].set_xlabel("% tiles removed"); axs[0].set_ylabel("mean change in log-risk"); axs[0].legend(fontsize=6)
    axs[1].set_xlabel("% tiles removed"); axs[1].set_ylabel("held-out C-index")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "deletion.pdf")); fig.savefig(os.path.join(OUT, "deletion.png"), dpi=200); plt.close(fig)

    # ---- hypothesis-free prototypes: k-means on a tile sample, ranked by mean contribution (final-model weights)
    w_all, b_all = fit_linear(X, t, e)
    samp_idx = [(i, j) for i in range(n) for j in rng.choice(len(bags[i]), 120, replace=False)]
    S = np.stack([bags[i][j] for i, j in samp_idx]).astype(np.float32)
    from sklearn.cluster import MiniBatchKMeans
    km16 = MiniBatchKMeans(n_clusters=16, random_state=0, batch_size=4096, n_init=3).fit(S)
    contrib = S @ w_all + b_all
    protos = []
    for c in range(16):
        m = km16.labels_ == c
        # case-level association: fraction of a case's tiles in this cluster vs outcome (C-index of prevalence)
        prev = np.zeros(n)
        for (i, _), lab in zip(samp_idx, km16.labels_):
            prev[i] += lab == c
        prev /= 120
        protos.append({"cluster": c, "n_tiles": int(m.sum()), "mean_contribution": float(contrib[m].mean()),
                       "prevalence_c_index": float(concordance_index(t, -prev, e))})
    protos.sort(key=lambda p: -p["mean_contribution"])
    json.dump(protos, open(os.path.join(OUT, "prototypes.json"), "w"), indent=1)
    np.savez(os.path.join(OUT, "prototype_members.npz"), labels=km16.labels_, case_idx=np.array([i for i, _ in samp_idx]),
             tile_idx=np.array([j for _, j in samp_idx]), contrib=contrib, order=np.array([p["cluster"] for p in protos]))

    summary = {"result": "paper_analysis", **cv, **km, "deletion_top10_delta": res["top"]["delta_risk"][4],
               "deletion_random10_delta": res["random"]["delta_risk"][4], "cindex_after_top10": res["top"]["c_index"][4],
               "cindex_after_random10": res["random"]["c_index"][4], "top_proto": protos[0], "bottom_proto": protos[-1]}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
