#!/usr/bin/env python3
"""Cluster centres and cohort references for the per-case report (low memory, one case at a time).

Centres are the means of the k-means members saved by paper_analysis.py on filtered tiles. Cohort values come from the
final model's predictions on stored training tiles. Writes models/linear_cox_uni2h_v2_bg095/prototypes.npz.
"""
import json, os
import numpy as np
R = __import__("os").environ.get("OWL_ROOT", ".")
M = f"{R}/models/linear_cox_uni2h_v2_bg095"
lin = np.load(f"{M}/linear_cox.npz"); w, b0 = lin["w"].astype(np.float32), float(lin["b"])
mem = np.load(f"{R}/results/paper_bg0.95/prototype_members.npz")
cases = json.load(open(f"{R}/results/paper_bg0.95/cv.json"))["cases"]
FEAT, BG = f"{R}/data/derived/features/uni2-h_20x_L0_k4000", f"{R}/data/derived/tile_bg"
K = 16
sums = np.zeros((K, 1536), np.float64); counts = np.zeros(K, np.int64)
S = []; idxs = []
def avail():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 1e6
years = []; labs = []
for i, c in enumerate(cases):
    assert avail() > 15, "low memory"
    c = c.removesuffix(".tif")
    f = np.load(f"{FEAT}/{c}.npz")["feats"].astype(np.float32)
    k = np.load(f"{BG}/{c}.npy").astype(np.float32) <= 0.95
    f = f[k] if k.any() else f
    years.append(float(np.interp(float((f @ w + b0).mean()), lin["risk_grid"], lin["years_grid"])))
    m = mem["case_idx"] == i
    t, l = mem["tile_idx"][m], mem["labels"][m]
    x = f[t]
    np.add.at(sums, l, x.astype(np.float64)); np.add.at(counts, l, 1)
    S.append(x.astype(np.float16)); labs.append(l)
    del f
cent = (sums / counts[:, None]).astype(np.float32)
# second pass on the kept samples only: assignment check and per-case cluster shares
agree = 0; n = 0; prev = np.zeros((len(cases), K), np.float32); total = np.zeros(K, np.float64); cnt = np.zeros(K, np.int64)
for i, (x, l) in enumerate(zip(S, labs)):
    x = x.astype(np.float32)
    a = ((x[:, None, :] - cent[None, :, :]) ** 2).sum(-1).argmin(1)
    agree += int((a == l).sum()); n += len(l)
    prev[i] = np.bincount(a, minlength=K) / len(a)
    sc = x @ w + b0; np.add.at(total, a, sc.astype(np.float64)); np.add.at(cnt, a, 1)
mean_score = (total / np.maximum(cnt, 1)).astype(np.float32)
np.savez(f"{M}/prototypes.npz", centroids=cent, cohort_share_q25=np.percentile(prev, 25, axis=0).astype(np.float32),
         cohort_share_q50=np.percentile(prev, 50, axis=0).astype(np.float32), cohort_share_q75=np.percentile(prev, 75, axis=0).astype(np.float32),
         cohort_mean_score=mean_score, cohort_years=np.sort(np.array(years, np.float32)))
print(json.dumps({"result": "prototypes", "assign_agreement": round(agree / n, 4), "counts": counts.tolist(), "years_q": [round(float(q), 2) for q in np.percentile(years, [5, 25, 50, 75, 95])],
                  "mean_score_by_cluster": [round(float(s), 3) for s in mean_score], "bytes": os.path.getsize(f"{M}/prototypes.npz")}))
