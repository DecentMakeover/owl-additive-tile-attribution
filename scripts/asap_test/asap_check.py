"""x86 check: masks written with ASAP the way the organisers' notebook writes them, read back by our container code."""
import ast, json, os, sys, types
import numpy as np, tifffile
sys.path.insert(0, "/opt/ASAP/bin")
import multiresolutionimageinterface as mir
SRC = open("/code/owl_pipeline.py").read()
ns = {"np": np, "tifffile": tifffile, "os": os}
for n in ast.parse(SRC).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("tiff_mpp", "read_mask", "tile_grid"):
        exec(ast.get_source_segment(SRC, n), ns)
read_mask, tile_grid = ns["read_mask"], ns["tile_grid"]
case, mask_fp, heat_fp, out = sys.argv[1:5]
orig, mpp, _ = read_mask(mask_fp)
with tifffile.TiffFile(mask_fp) as t:
    raw = t.series[0].levels[0].asarray(); n_levels = len(t.series[0].levels)
print(json.dumps({"mask": list(orig.shape), "mpp": mpp, "values": np.unique(raw).tolist(), "levels": n_levels}), flush=True)
r = mir.MultiResolutionImageReader(); im = r.open(mask_fp)
sp = im.getSpacing()[0]; print(json.dumps({"asap_reads_original_spacing": sp, "our_mpp": mpp}), flush=True)
# notebook's removal and writer settings
tile = 32
h, w = raw.shape
ed = raw.copy()
rows, cols = np.nonzero(np.add.reduceat(np.add.reduceat((raw == 1).astype(np.int64), np.arange(0, h, tile), axis=0), np.arange(0, w, tile), axis=1) >= 0.1 * tile ** 2)
sel = np.random.default_rng(33).permutation(len(rows))[:int(np.ceil(0.32 * len(rows)))]
for a, b in zip(rows[sel], cols[sel]):
    ed[a * tile:(a + 1) * tile, b * tile:(b + 1) * tile] = 0
g = lambda name, grp: getattr(mir, f"{grp}_{name}") if hasattr(mir, f"{grp}_{name}") else getattr(mir, name)
wr = mir.MultiResolutionImageWriter(); wr.openFile(out); wr.setTileSize(512)
wr.setCompression(g("LZW", "Compression")); wr.setDataType(g("UChar", "DataType"))
wr.setInterpolation(g("NearestNeighbor", "Interpolation")); wr.setColorType(g("Monochrome", "ColorType"))
if hasattr(wr, "setMaxNumberOfPyramidLevels"): wr.setMaxNumberOfPyramidLevels(n_levels)
wr.writeImageInformation(w, h)
v = mir.vector_double(); v.push_back(sp); v.push_back(sp); wr.setSpacing(v)
for y in range(0, h, 512):
    for x in range(0, w, 512):
        part = np.zeros((512, 512), np.uint8); p = ed[y:y + 512, x:x + 512]; part[:p.shape[0], :p.shape[1]] = p
        wr.writeBaseImagePart(part.flatten())
wr.finishImage(); del wr
got, got_mpp, _ = read_mask(out)
slide = types.SimpleNamespace(mpp=0.2425)
c1, s1, b1 = tile_grid((ed > 0).astype(np.uint8), mpp, slide, 108.64)
c2, s2, b2 = tile_grid(got, got_mpp, slide, 108.64)
res = {"written_shape": list(got.shape), "written_mpp": got_mpp, "mpp_rel_diff": abs(got_mpp - mpp) / mpp, "pixels_equal": bool(np.array_equal(got, (ed > 0).astype(np.uint8))),
       "box_px": [int(b1), int(b2)], "grid_equal": bool(np.array_equal(c1, c2)), "n_tiles": int(len(c2))}
# our heatmap opened by ASAP, as the notebook opens it
hm = r.open(heat_fp); hd = hm.getDimensions(); ours = tifffile.imread(heat_fp, key=0)
patch = np.asarray(hm.getUCharPatch(0, 0, int(hd[0]), int(hd[1]), 0)).reshape(int(hd[1]), int(hd[0]), -1)[..., 0]
res.update({"heat_dims": [int(hd[0]), int(hd[1])], "heat_spacing": hm.getSpacing()[0], "heat_levels": hm.getNumberOfLevels(), "heat_equal_tifffile": bool(np.array_equal(patch, ours)), "heat_on_mask_grid": list(ours.shape) == list(raw.shape)})
print(json.dumps({"result": "asap_check", "case": case, **res}), flush=True)
ok = res["mpp_rel_diff"] < 1e-3 and res["pixels_equal"] and res["grid_equal"] and res["heat_equal_tifffile"] and res["heat_on_mask_grid"]
sys.exit(0 if ok else 1)
