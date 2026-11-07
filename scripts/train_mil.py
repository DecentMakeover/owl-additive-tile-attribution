#!/usr/bin/env python3
"""Cross-validated BCR survival models on extracted tile features.

  train_mil.py --features data/derived/features/uni2-h_10x_L1_k8000 --model meanpool_cox
  train_mil.py --features ... --model abmil --epochs 20 --repeats 3

meanpool_cox: mean tile feature -> PCA(64) -> lifelines CoxPH (penalized). Cheap reference.
abmil: gated-attention MIL, discrete-time survival NLL over event-time quartile bins; per-bag tile subsampling
  during training. Risk = -expected time over bins; predicted years = restricted mean survival time.
Metric: Harrell's C-index on held-out folds (repeated stratified 5-fold, stratified by event).
Writes results/cv_<model>_<featdir>.json (per-fold C-index + out-of-fold predictions); prints one JSON line.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_data(feat_dir):
    labels = {}
    with open(os.path.join(ROOT, "data/raw/labels/training_labels.csv")) as f:
        for r in csv.DictReader(f):
            labels[r["case_id"].removesuffix(".tif")] = (float(r["follow_up_years"]), int(r["event"]))
    cases, bags = [], []
    for c in sorted(labels):
        p = os.path.join(feat_dir, f"{c}.npz")
        if os.path.exists(p):
            cases.append(c)
            bags.append(np.load(p)["feats"])
    t = np.array([labels[c][0] for c in cases])
    e = np.array([labels[c][1] for c in cases])
    return cases, bags, t, e


def folds(e, k, seed):
    rng = np.random.default_rng(seed)
    out = np.empty(len(e), int)
    for cls in (0, 1):
        idx = rng.permutation(np.nonzero(e == cls)[0])
        out[idx] = np.arange(len(idx)) % k
    return out


# ---------------- mean-pool + Cox ----------------
def fit_meanpool(train_x, t, e, test_x):
    mu, sd = train_x.mean(0), train_x.std(0) + 1e-6
    a, b = (train_x - mu) / sd, (test_x - mu) / sd
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    comp = vt[:64].T
    za, zb = a @ comp, b @ comp
    import pandas as pd
    df = pd.DataFrame(za, columns=[f"p{i}" for i in range(za.shape[1])]).assign(T=t, E=e)
    cph = CoxPHFitter(penalizer=1.0).fit(df, "T", "E")
    risk = cph.predict_partial_hazard(pd.DataFrame(zb, columns=df.columns[:-2])).to_numpy()
    years = cph.predict_median(pd.DataFrame(zb, columns=df.columns[:-2])).to_numpy()
    years = np.where(np.isfinite(years), years, t.max())
    return np.log(risk), years


# ---------------- ABMIL ----------------
class ABMIL(nn.Module):
    def __init__(self, d_in, n_bins, d=256, p=0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(p))
        self.a = nn.Sequential(nn.Linear(d, 128), nn.Tanh())
        self.b = nn.Sequential(nn.Linear(d, 128), nn.Sigmoid())
        self.w = nn.Linear(128, 1)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d, n_bins))

    def forward(self, x):  # x [N, D] -> hazards logits [n_bins], attention [N]
        h = self.fc(x)
        att = torch.softmax(self.w(self.a(h) * self.b(h)).squeeze(-1), dim=0)
        return self.head((att.unsqueeze(-1) * h).sum(0)), att


def nll_loss(logits, y_bin, event, eps=1e-7):
    """Discrete-time survival NLL (Zadeh & Schmid 2020) for one bag; censored = survived through its bin."""
    haz = torch.sigmoid(logits)
    surv = torch.cumprod(1 - haz, 0)
    s_prev = torch.cat([torch.ones(1, device=logits.device), surv])[y_bin]
    if event:
        return -(torch.log(s_prev + eps) + torch.log(haz[y_bin] + eps))
    return -torch.log(surv[y_bin] + eps)


def fit_abmil(train_bags, t, e, test_bags, args, dev):
    edges = np.quantile(t[e == 1], [0.25, 0.5, 0.75]) if e.sum() >= 4 else np.quantile(t, [0.25, 0.5, 0.75])
    cut = np.concatenate([[0.0], edges, [max(t.max(), edges[-1]) + 1e-3]])
    y_bin = np.clip(np.searchsorted(cut, t, side="right") - 1, 0, len(cut) - 2)
    model = ABMIL(train_bags[0].shape[1], len(cut) - 1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    model.train()
    for _ in range(args.epochs):
        for i in rng.permutation(len(train_bags)):
            x = train_bags[i]
            if len(x) > args.train_tiles:
                x = x[rng.choice(len(x), args.train_tiles, replace=False)]
            logits, _ = model(torch.from_numpy(x).float().to(dev))
            loss = nll_loss(logits, int(y_bin[i]), int(e[i]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    fit_abmil.last = (model, cut)  # for --save-final
    widths = np.diff(cut)
    risks, years = [], []
    with torch.no_grad():
        for x in test_bags:
            logits, _ = model(torch.from_numpy(x).float().to(dev))
            surv = torch.cumprod(1 - torch.sigmoid(logits), 0).cpu().numpy()
            rmst = float((np.concatenate([[1.0], surv[:-1]]) * widths).sum())  # restricted mean survival time
            risks.append(-rmst)
            years.append(rmst)
    return np.array(risks), np.array(years)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--model", choices=("meanpool_cox", "abmil"), default="meanpool_cox")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--train-tiles", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-final", help="abmil only: retrain on all cases and write abmil.pt + owl_config.json here")
    ap.add_argument("--tile-um", type=float, default=448 * 0.2425)
    ap.add_argument("--max-tiles", type=int, default=4000)
    args = ap.parse_args()
    t0 = time.time()
    feat_dir = args.features if os.path.isabs(args.features) else os.path.join(ROOT, args.features)
    cases, bags, t, e = load_data(feat_dir)
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    if args.model == "meanpool_cox":
        bags_m = np.stack([b.astype(np.float32).mean(0) for b in bags])

    cidx, oof = [], []
    for rep in range(args.repeats):
        f = folds(e, args.folds, args.seed + rep)
        pred_risk, pred_years = np.zeros(len(cases)), np.zeros(len(cases))
        for k in range(args.folds):
            tr, te = np.nonzero(f != k)[0], np.nonzero(f == k)[0]
            if args.model == "meanpool_cox":
                r, y = fit_meanpool(bags_m[tr], t[tr], e[tr], bags_m[te])
            else:
                r, y = fit_abmil([bags[i] for i in tr], t[tr], e[tr], [bags[i] for i in te], args, dev)
            pred_risk[te], pred_years[te] = r, y
            cidx.append(concordance_index(t[te], -r, e[te]))
        oof.append({"repeat": rep, "c_index_pooled": concordance_index(t, -pred_risk, e),
                    "c_index_years": concordance_index(t, pred_years, e),
                    "risk": pred_risk.round(5).tolist(), "years": pred_years.round(4).tolist()})

    tag = f"{args.model}_{os.path.basename(feat_dir.rstrip('/'))}"
    out = os.path.join(ROOT, "results", f"cv_{tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    summary = {"result": "train_mil", "model": args.model, "features": os.path.basename(feat_dir.rstrip("/")),
               "n_cases": len(cases), "events": int(e.sum()), "folds": args.folds, "repeats": args.repeats,
               "c_index_mean": round(float(np.mean(cidx)), 4), "c_index_sd": round(float(np.std(cidx)), 4),
               "c_index_pooled_mean": round(float(np.mean([o["c_index_pooled"] for o in oof])), 4),
               "secs": round(time.time() - t0), "out": out}
    with open(out, "w") as fh:
        json.dump({**summary, "args": vars(args), "cases": cases, "fold_c_index": cidx, "oof": oof}, fh)
    if args.save_final and args.model == "abmil":
        fit_abmil(bags, t, e, bags[:1], args, dev)
        model, cut = fit_abmil.last
        os.makedirs(args.save_final, exist_ok=True)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(args.save_final, "abmil.pt"))
        oof_years = np.array(oof[0]["years"])
        cfg = {"d_in": int(bags[0].shape[1]), "n_bins": len(cut) - 1, "cut": [float(c) for c in cut],
               "risk_years": [float(np.percentile(oof_years, 33.3)), float(np.percentile(oof_years, 66.7))],
               "max_tiles": args.max_tiles, "tile_um": args.tile_um, "features": summary["features"],
               "cv_c_index_mean": summary["c_index_mean"]}
        json.dump(cfg, open(os.path.join(args.save_final, "owl_config.json"), "w"), indent=2)
        summary["final_model"] = args.save_final
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
