#!/usr/bin/env python3
"""Model tuning on background-filtered UNI2-h features (CPU). Same 5x5 stratified folds as paper_analysis.

A. linear Cox on the mean embedding: PCA k x ridge penalizer grid.
B. additive MLP Cox: slide log-risk = mean_i f(x_i), f = small MLP (keeps exact per-tile attribution);
   Breslow partial likelihood over all training slides per step, 512 tiles sampled per slide per epoch.
Writes results/tune_models.json; prints one JSON line per config and a summary.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

R = __import__("os").environ.get("OWL_ROOT", ".")
sys.path.insert(0, os.path.join(R, "scripts"))
os.environ.setdefault("OWL_BG_T", "0.95")
import paper_analysis as pa  # noqa: E402  (filtered load, folds)

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))


def fit_linear(X, t, e, k, pen):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    comp = np.linalg.svd(Z, full_matrices=False)[2][:k].T
    cols = [f"p{i}" for i in range(k)]
    cph = CoxPHFitter(penalizer=pen).fit(pd.DataFrame(Z @ comp, columns=cols).assign(T=t, E=e), "T", "E")
    beta = cph.params_[cols].to_numpy()
    return lambda Xn: ((Xn - mu) / sd) @ comp @ beta


def cox_loss(risk, t, e):
    order = torch.argsort(t, descending=True)
    r, ev = risk[order], e[order]
    lse = torch.logcumsumexp(r, 0)
    return -((r - lse) * ev).sum() / ev.sum().clamp(min=1)


def fit_additive(bags, t, e, hidden, wd, epochs=150, lr=1e-3, n_tiles=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    allx = np.concatenate([b[rng.choice(len(b), min(len(b), 2048), replace=False)] for b in bags]).astype(np.float32)
    mu, sd = torch.from_numpy(allx.mean(0)), torch.from_numpy(allx.std(0) + 1e-6)
    net = nn.Sequential(nn.Linear(bags[0].shape[1], hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    tt, ee = torch.tensor(t, dtype=torch.float32), torch.tensor(e, dtype=torch.float32)
    for _ in range(epochs):
        xs = [torch.from_numpy(b[rng.choice(len(b), min(len(b), n_tiles), replace=False)].astype(np.float32)) for b in bags]
        lens = [len(x) for x in xs]
        s = net(((torch.cat(xs) - mu) / sd)).squeeze(-1)
        risk = torch.stack([c.mean() for c in torch.split(s, lens)])
        loss = cox_loss(risk, tt, ee)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()

    def predict(test_bags):
        with torch.no_grad():
            return np.array([net((torch.from_numpy(b.astype(np.float32)) - mu) / sd).mean().item() for b in test_bags])
    return predict


def cv(fn_fit, X, bags, t, e, use_bags):
    cidx = []
    for rep in range(5):
        f5 = pa.folds(e, 5, rep)
        for k in range(5):
            tr, te = np.nonzero(f5 != k)[0], np.nonzero(f5 == k)[0]
            if use_bags:
                pred = fn_fit([bags[i] for i in tr], t[tr], e[tr])([bags[i] for i in te])
            else:
                pred = fn_fit(X[tr], t[tr], e[tr])(X[te])
            cidx.append(concordance_index(t[te], -pred, e[te]))
    return float(np.mean(cidx)), float(np.std(cidx))


def main():
    cases, bags, _, t, e = pa.load()
    X = np.stack([b.astype(np.float32).mean(0) for b in bags])
    out = {}
    for k in (16, 32, 64, 128):
        for pen in (0.1, 0.3, 1.0, 3.0, 10.0):
            t0 = time.time(); m, s = cv(lambda Xa, ta, ea: fit_linear(Xa, ta, ea, k, pen), X, bags, t, e, False)
            out[f"linear_k{k}_pen{pen}"] = {"c_mean": m, "c_sd": s}
            print(json.dumps({"cfg": f"linear_k{k}_pen{pen}", "c_mean": round(m, 4), "c_sd": round(s, 4), "secs": round(time.time() - t0)}), flush=True)
    for hidden in (32, 128):
        for wd in (1e-4, 1e-2):
            t0 = time.time(); m, s = cv(lambda ba, ta, ea: fit_additive(ba, ta, ea, hidden, wd), X, bags, t, e, True)
            out[f"additive_h{hidden}_wd{wd}"] = {"c_mean": m, "c_sd": s}
            print(json.dumps({"cfg": f"additive_h{hidden}_wd{wd}", "c_mean": round(m, 4), "c_sd": round(s, 4), "secs": round(time.time() - t0)}), flush=True)
    json.dump(out, open(os.path.join(R, "results/tune_models.json"), "w"), indent=1)
    best = max(out, key=lambda k: out[k]["c_mean"])
    print(json.dumps({"result": "tune_models", "best": best, **out[best], "reference_linear_k64_pen1": out["linear_k64_pen1.0"]}))


if __name__ == "__main__":
    main()
