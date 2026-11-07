import json, os, sys
import numpy as np
from lifelines.utils import concordance_index
R = __import__("os").environ.get("OWL_ROOT", "."); sys.path.insert(0, os.path.join(R, "scripts"))
import paper_analysis as pa
cases, bags, _, t, e = pa.load()
fr = [np.load(os.path.join(R, "data/derived/tile_bg", f"{c}.npy")).astype(np.float32) for c in cases]
mem = np.load(os.path.join(R, "results/paper/prototype_members.npz"))
lab = mem["labels"]; ci = mem["case_idx"]; ti = mem["tile_idx"]
bgm = np.array([fr[c][j] for c, j in zip(ci, ti)])
print("prototype bg-fraction medians:", {int(k): round(float(np.median(bgm[lab == k])), 2) for k in np.unique(lab)})
for T in (0.9, 0.95, 0.98):
    X = np.stack([(b[f <= T] if (f <= T).any() else b).astype(np.float32).mean(0) for b, f in zip(bags, fr)])
    cidx = []
    for rep in range(5):
        f5 = pa.folds(e, 5, rep)
        for k in range(5):
            tr, te = np.nonzero(f5 != k)[0], np.nonzero(f5 == k)[0]
            w, b = pa.fit_linear(X[tr], t[tr], e[tr]); cidx.append(concordance_index(t[te], -(X[te] @ w + b), e[te]))
    print(json.dumps({"T": T, "kept": round(float(np.mean(np.concatenate(fr) <= T)), 4), "c_mean": round(float(np.mean(cidx)), 4), "c_sd": round(float(np.std(cidx)), 4)}), flush=True)
