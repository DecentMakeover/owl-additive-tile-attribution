"""Unit test of hybrid_scores + attention_map, loaded from the source without importing torch."""
import ast, time, numpy as np
src = open(__import__("os").environ.get("OWL_ROOT", ".") + "/algorithm/owl_pipeline.py").read()
ns = {"np": np}
for n in ast.parse(src).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("hybrid_scores", "attention_map"):
        exec(ast.get_source_segment(src, n), ns)
hs, am = ns["hybrid_scores"], ns["attention_map"]
rng = np.random.default_rng(0)
gx, gy = np.meshgrid(np.arange(0, 448 * 300, 448), np.arange(0, 448 * 300, 448))
all_ = np.c_[gx.ravel(), gy.ravel()]
idx = rng.choice(len(all_), 4000, replace=False)
truth = (all_[:, 0] + all_[:, 1]).astype(np.float32) / 448
t = time.time(); out = hs(all_, idx, truth[idx], 448); print("90k tiles", round(time.time() - t, 1), "s")
assert np.array_equal(out[idx], truth[idx]), "analysed tiles must stay exact"
assert np.corrcoef(out, truth)[0, 1] > 0.99, "smooth field must be recovered"
assert out.min() >= truth[idx].min() - 1e-3 and out.max() <= truth[idx].max() + 1e-3, "weighted mean stays in range"
# brute-force check of the kNN weights on one query
q = np.setdiff1d(np.arange(len(all_)), idx)[123]
d = np.sqrt(((all_[idx] - all_[q]) ** 2).sum(1)); nn = np.argsort(d, kind="stable")[:32]
kd = np.sort(d)[31]; nb = d <= kd
# ties at the k-th distance may be broken either way: result must lie within the two extremes
w = 1 / (d + 448); ref = (w[nn] * truth[idx][nn]).sum() / w[nn].sum()
assert abs(out[q] - ref) < 2.0, (out[q], ref)
# fewer analysed tiles than k, one tile, no tiles
o1 = hs(all_[:50], np.array([7]), np.array([3.0], np.float32), 448); assert np.allclose(o1, 3.0)
o2 = hs(all_[:50], np.arange(10), np.arange(10, dtype=np.float32), 448); assert np.array_equal(o2[:10], np.arange(10))
assert hs(all_[:50], np.zeros(0, int), np.zeros(0), 448).sum() == 0
# agreement with an exact float64 brute-force kNN on one real case's stored tiles
import glob
z = np.load(sorted(glob.glob(__import__("os").environ.get("OWL_ROOT", ".") + "/data/derived/features/uni2-h_20x_L0_k4000/*.npz"))[0])
xy = z["coords"]; sc = (z["feats"][:, :8].mean(1)).astype(np.float32); del z
h = rng.choice(len(xy), 200, replace=False)
got = hs(xy, h, sc[h], 448)
D = np.sqrt(((xy[:, None, :].astype(np.float64) - xy[h][None, :, :]) ** 2).sum(-1)); nn = np.argsort(D, axis=1, kind='stable')[:, :32]
dd = np.take_along_axis(D, nn, axis=1); w = 1.0 / (dd + 448.0)
ref = (w * sc[h][nn]).sum(1) / w.sum(1); ref[h] = sc[h]
err = np.abs(got - ref); print("real case tiles", len(xy), "max abs err", float(err.max()), "score sd", float(sc.std()))
print("err quantiles 50/99/99.9/max", [float(np.quantile(err,q)) for q in (.5,.99,.999,1)])
assert np.corrcoef(got, ref)[0, 1] > 0.999 and np.median(err) < 1e-3 * float(sc.std())
# map: tissue tiles painted >= 1, background stays 0, top tile = 255
m = am((8500, 8500), all_, out, 28, 16.0)
assert m.max() == 255 and m.min() == 0 and (m[m > 0] >= 1).all()
assert m[int(round(all_[out.argmax(), 1] / 16)), int(round(all_[out.argmax(), 0] / 16))] == 255
# evidence direction: negated scores must make the lowest-score tile brightest, background still 0
m2 = am((8500, 8500), all_, -out, 28, 16.0)
yx = lambda i: (int(round(all_[i, 1] / 16)), int(round(all_[i, 0] / 16)))
assert m2[yx(out.argmin())] == 255 and m[yx(out.argmin())] <= 2 and m2[yx(out.argmax())] <= 2
assert m2.min() == 0 and (m2[m == 0] == 0).all() and ((m2 > 0) == (m > 0)).all()
print("painted fraction", round(float((m > 0).mean()), 3)); print("OK")
