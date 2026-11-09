"""OWL inference pipeline: WSI + tissue mask -> BCR years, risk class, attention heatmap TIFF, PDF report.

Model directory layout (/opt/ml/model on Grand Challenge):
  uni2-h/pytorch_model.bin    UNI2-h weights (MahmoodLab/UNI2-h, pinned revision)
  abmil.pt                    ABMIL state_dict
  owl_config.json             {"d_in", "n_bins", "cut", "risk_years": [high_below, low_above], "max_tiles", "tile_um"}
"""
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import zarr

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
UNI2_KWARGS = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                   mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                   act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)


def log(msg):
    print(f"[owl {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- inputs
def find_image(location):
    files = sorted(glob.glob(str(Path(location) / "*.tif")) + glob.glob(str(Path(location) / "*.tiff"))
                   + glob.glob(str(Path(location) / "*.mha")))
    if not files:
        raise FileNotFoundError(f"no image in {location}")
    return files[0]


def tiff_mpp(page):
    """Microns per pixel from TIFF X resolution (centimeter or inch units)."""
    num, den = page.tags["XResolution"].value
    unit = page.tags["ResolutionUnit"].value if "ResolutionUnit" in page.tags else 2
    per_um = {3: 1e4, 2: 25400.0}.get(int(unit))
    if not per_um or num == 0:
        return None
    return per_um * den / num


def read_mask(path):
    """Returns (mask uint8 0/1 [H, W], mpp, reference TiffPage-or-None)."""
    if path.endswith(".mha"):
        import SimpleITK as sitk
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img)
        arr = arr[..., 0] if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4) else arr.squeeze()
        return (arr > 0).astype(np.uint8), float(img.GetSpacing()[0]) * 1000.0, None
    with tifffile.TiffFile(path) as t:
        page = t.pages[0]
        return (t.series[0].levels[0].asarray() > 0).astype(np.uint8), tiff_mpp(page), page


class Slide:
    """Level-0 random access to a pyramidal TIFF WSI via zarr."""

    def __init__(self, path):
        self.store = tifffile.imread(path, aszarr=True)
        z = zarr.open(self.store, mode="r")
        self.levels = [z[k] for k in sorted(z.array_keys(), key=int)] if hasattr(z, "array_keys") else [z]
        with tifffile.TiffFile(path) as t:
            self.mpp = tiff_mpp(t.pages[0])
            self.level_shapes = [lv.shape[:2] for lv in t.series[0].levels]
        self.shape = self.level_shapes[0]

    def read(self, x, y, size):
        t = np.asarray(self.levels[0][y:y + size, x:x + size, :3])
        if t.shape[:2] != (size, size):
            t = np.pad(t, ((0, size - t.shape[0]), (0, size - t.shape[1]), (0, 0)), constant_values=255)
        return t

    def thumbnail(self, max_side=1600):
        i = next((k for k, s in enumerate(self.level_shapes) if max(s) <= max_side * 2), len(self.level_shapes) - 1)
        return np.asarray(self.levels[i][:, :, :3]), self.level_shapes[0][0] / self.level_shapes[i][0]

    def close(self):
        self.store.close()


# ---------------------------------------------------------------- tiling
def tile_grid(mask, mask_mpp, slide, tile_um, min_tissue=0.5):
    """Tissue boxes of tile_um microns. Returns (coords L0 [N,2] int64, box size L0 px, box size mask px)."""
    size0 = int(round(tile_um / slide.mpp))
    b = max(1, int(round(tile_um / mask_mpp)))
    h, w = (mask.shape[0] // b) * b, (mask.shape[1] // b) * b
    frac = mask[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))
    ys, xs = np.nonzero(frac >= min_tissue)
    scale = mask_mpp / slide.mpp  # L0 px per mask px
    coords = np.stack([np.round(xs * b * scale), np.round(ys * b * scale)], axis=1).astype(np.int64)
    return coords, size0, b


def background_fraction(slide, coords, size0, target_ds=16):
    """Per-tile background fraction from the pyramid level closest to 1/16 resolution.

    A pixel is background if bright (min RGB > 215) or unsaturated (max - min < 18); box means come from a
    summed-area table, so the cost is one low-resolution read regardless of the number of tiles.
    """
    ds_all = [slide.level_shapes[0][0] / s[0] for s in slide.level_shapes]
    lvl = int(np.argmin([abs(d - target_ds) for d in ds_all]))
    ds = ds_all[lvl]
    img = np.asarray(slide.levels[lvl][:, :, :3]).astype(np.int16)
    mn, mx = img.min(-1), img.max(-1)
    bg = ((mn > 215) | ((mx - mn) < 18)).astype(np.float32)
    del img, mn, mx
    sat = np.zeros((bg.shape[0] + 1, bg.shape[1] + 1), np.float64)
    sat[1:, 1:] = bg.cumsum(0).cumsum(1)
    s = max(1, int(round(size0 / ds)))
    x0 = np.clip((coords[:, 0] / ds).astype(np.int64), 0, bg.shape[1])
    y0 = np.clip((coords[:, 1] / ds).astype(np.int64), 0, bg.shape[0])
    x1, y1 = np.clip(x0 + s, 0, bg.shape[1]), np.clip(y0 + s, 0, bg.shape[0])
    area = np.maximum(1, (x1 - x0) * (y1 - y0))
    total = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
    return (total / area).astype(np.float32)


def select_tiles(coords, k):
    """Position-hash selection: stable under removal of other tiles (perturbation-faithfulness friendly)."""
    if len(coords) <= k:
        return np.arange(len(coords))
    x = coords[:, 0].astype(np.uint64)
    y = coords[:, 1].astype(np.uint64)
    h = (x * np.uint64(0x9E3779B97F4A7C15)) ^ (y * np.uint64(0xC2B2AE3D27D4EB4F))
    h ^= h >> np.uint64(31)
    return np.sort(np.argsort(h, kind="stable")[:k])


# ---------------------------------------------------------------- models
class ABMIL(nn.Module):
    def __init__(self, d_in, n_bins, d=256, p=0.25):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(p))
        self.a = nn.Sequential(nn.Linear(d, 128), nn.Tanh())
        self.b = nn.Sequential(nn.Linear(d, 128), nn.Sigmoid())
        self.w = nn.Linear(128, 1)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d, n_bins))

    def forward(self, x):
        h = self.fc(x)
        att = torch.softmax(self.w(self.a(h) * self.b(h)).squeeze(-1), dim=0)
        return self.head((att.unsqueeze(-1) * h).sum(0)), att


class Model:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.cfg = json.loads((model_dir / "owl_config.json").read_text())
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        t0 = time.time()
        enc = timm.create_model("vit_giant_patch14_224", pretrained=False, **UNI2_KWARGS)
        enc.load_state_dict(torch.load(model_dir / "uni2-h" / "pytorch_model.bin", map_location="cpu"), strict=True)
        self.encoder = enc.eval().to(self.device, self.dtype)
        self.kind = self.cfg.get("model", "abmil")
        if self.kind == "linear_cox":
            lin = np.load(model_dir / "linear_cox.npz")
            self.w = torch.from_numpy(lin["w"]).to(self.device)
            self.b = float(lin["b"])
            self.risk_grid, self.years_grid = lin["risk_grid"], lin["years_grid"]
            proto_fp = model_dir / "prototypes.npz"
            self.proto = dict(np.load(proto_fp)) if proto_fp.exists() else None
        else:
            self.abmil = ABMIL(self.cfg["d_in"], self.cfg["n_bins"])
            self.abmil.load_state_dict(torch.load(model_dir / "abmil.pt", map_location="cpu"))
            self.abmil.eval().to(self.device)
        self.mean = torch.tensor(IMAGENET[0], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET[1], device=self.device).view(1, 3, 1, 1)
        log(f"models loaded on {self.device} in {time.time() - t0:.1f}s")

    @torch.inference_mode()
    def features(self, slide, coords, size0, batch=64, threads=8):
        feats = []
        with ThreadPoolExecutor(threads) as ex:
            for i in range(0, len(coords), batch):
                tiles = np.stack(list(ex.map(lambda c: slide.read(int(c[0]), int(c[1]), size0), coords[i:i + batch])))
                x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float().div_(255)
                x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
                feats.append(self.encoder(((x - self.mean) / self.std).to(self.dtype)).float())
        return torch.cat(feats)

    @torch.inference_mode()
    def predict(self, feats):
        """Returns (years, risk class, per-tile attribution [N], extra). Higher attribution = pushes toward recurrence."""
        hi, lo = self.cfg["risk_years"]
        if self.kind == "linear_cox":
            # Linear Cox on mean-pooled features: slide risk is exactly the mean of per-tile scores.
            tile_scores = (feats.to(self.device).float() @ self.w + self.b).cpu().numpy()
            risk_score = float(tile_scores.mean())
            years = float(np.interp(risk_score, self.risk_grid, self.years_grid))
            extra = {"risk_score": risk_score}
            attribution = tile_scores
        else:
            logits, att = self.abmil(feats.to(self.device))
            surv = torch.cumprod(1 - torch.sigmoid(logits), 0).cpu().numpy()
            widths = np.diff(np.asarray(self.cfg["cut"], dtype=float))
            years = float((np.concatenate([[1.0], surv[:-1]]) * widths).sum())
            extra = {"survival": surv}
            attribution = att.float().cpu().numpy()
        risk = "high" if years < hi else ("low" if years > lo else "medium")
        return years, risk, attribution, extra


# ---------------------------------------------------------------- outputs
def hybrid_scores(coords_all, idx, scores, tile_size0, k=32, chunk=8000):
    """Score for every tissue tile: exact on analysed tiles (idx), elsewhere the distance-weighted mean of the
    k nearest analysed tiles, weights 1 / (distance + tile size). Estimates are not measured contributions."""
    scores = np.asarray(scores, np.float32)
    out = np.zeros(len(coords_all), np.float32)
    if len(scores) == 0 or len(coords_all) == 0:
        return out
    q = np.asarray(coords_all, np.float32)
    a = q[idx]
    k = min(k, len(a))
    for start in range(0, len(q), chunk):
        p = q[start:start + chunk]
        d2 = ((p[:, None, :] - a[None, :, :]) ** 2).sum(-1)
        nn = np.argpartition(d2, k - 1, axis=1)[:, :k] if k < len(a) else np.broadcast_to(np.arange(len(a)), d2.shape)
        wt = 1.0 / (np.sqrt(np.take_along_axis(d2, nn, axis=1)) + float(tile_size0))
        out[start:start + chunk] = (wt * scores[nn]).sum(1) / wt.sum(1)
    out[idx] = scores  # analysed tiles keep their exact score
    return out


def attention_map(mask_shape, coords, att, b, scale):
    """uint8 map at mask resolution: rank-scaled attention painted on each tile's footprint (0 = not attended)."""
    m = np.zeros(mask_shape, np.uint8)
    if len(att) == 0:
        return m
    ranks = np.argsort(np.argsort(att))
    vals = np.maximum(1, np.round(255 * (ranks + 1) / len(att))).astype(np.uint8)  # top tile = 255, analysed >= 1
    for (x, y), v in zip(coords, vals):
        mx, my = int(round(x / scale)), int(round(y / scale))
        m[my:my + b, mx:mx + b] = v
    return m


def write_pyramid_tiff(path, arr, mpp, ref_page=None, min_side=256):
    """BigTIFF, flat chain of 2x-downsampled levels, 512 tiles, LZW, uint8 minisblack (mirrors the provided masks)."""
    if ref_page is not None and "XResolution" in ref_page.tags:
        res0 = ref_page.tags["XResolution"].value
        xres = res0[0] / res0[1]
    else:
        xres = 1e4 / mpp  # pixels per centimeter
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with tifffile.TiffWriter(path, bigtiff=True) as tw:
        level, k = arr, 0
        while True:
            tw.write(level, tile=(512, 512), compression="lzw", photometric="minisblack",
                     resolution=(xres / 2 ** k, xres / 2 ** k), resolutionunit="CENTIMETER",
                     subfiletype=1 if k else 0)
            if min(level.shape) <= min_side:
                break
            h, w = level.shape[0] // 2 * 2, level.shape[1] // 2 * 2
            level = level[:h, :w].reshape(h // 2, 2, w // 2, 2).max(axis=(1, 3))
            k += 1


def write_report(path, years, risk, thumb, heat_small, top_tiles, n_tiles, n_grid, notes, low_tiles=None,
                 map_title="Tile attribution (brighter = pushes the prediction towards earlier recurrence)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "OWL - interpretable BCR prediction", fontsize=16, weight="bold")
        fig.text(0.07, 0.915, f"Predicted time to biochemical recurrence: {years:.2f} years    Risk group: {risk.upper()}", fontsize=11)
        fig.text(0.07, 0.895, f"Tiles analysed: {n_tiles} of {n_grid} tissue tiles (~0.49 um/px, 224 px)", fontsize=9)
        ax = fig.add_axes([0.07, 0.52, 0.86, 0.35])
        ax.imshow(thumb)
        if heat_small is not None:
            ax.imshow(np.ma.masked_where(heat_small == 0, heat_small), cmap="inferno", alpha=0.55,
                      extent=(0, thumb.shape[1], thumb.shape[0], 0), interpolation="nearest")
        ax.set_title(map_title, fontsize=9)
        ax.axis("off")
        low_tiles = low_tiles or []
        labelled = [(t, f"raises risk {i + 1}" if low_tiles else f"top-{i + 1}") for i, t in enumerate(top_tiles[:8])]
        labelled += [(t, f"lowers risk {i + 1}") for i, t in enumerate(low_tiles[:4])]
        for i, (tile, label) in enumerate(labelled):
            a = fig.add_axes([0.07 + (i % 4) * 0.22, 0.325 - (i // 4) * 0.195, 0.17, 0.17])
            a.imshow(tile)
            a.set_title(label, fontsize=7)
            a.axis("off")
        fig.text(0.07, 0.015, "\n".join(notes)[:900], fontsize=7, va="bottom", wrap=True)
        pdf.savefig(fig)
        plt.close(fig)


# ---------------------------------------------------------------- per-case report with concept attribution
def assign_clusters(feats, centroids, chunk=512):
    """Nearest cluster centre for each tile embedding (numpy, float32)."""
    out = np.zeros(len(feats), np.int64)
    for i in range(0, len(feats), chunk):
        x = feats[i:i + chunk]
        out[i:i + chunk] = ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(-1).argmin(1)
    return out


def edge_depth(mask, b, coords, scale):
    """Depth of each tile from the tissue edge on the tile grid: 1 = touches non-tissue, 2 = next layer, and so on."""
    h, w = (mask.shape[0] // b) * b, (mask.shape[1] // b) * b
    grid = mask[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3)) >= 0.5
    depth, cur, k = np.zeros(grid.shape, np.int32), grid.copy(), 0
    while cur.any():
        k += 1
        p = np.pad(cur, 1)
        er = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
        depth[cur & ~er] = k
        cur = er
    iy = np.clip(np.round(coords[:, 1] / (b * scale)).astype(int), 0, grid.shape[0] - 1)
    ix = np.clip(np.round(coords[:, 0] / (b * scale)).astype(int), 0, grid.shape[1] - 1)
    return depth[iy, ix]


def concept_table(scores, labels, proto):
    """Exact split of the slide score: term k = (share of tiles in cluster k) x (their mean score). Terms sum to the slide score."""
    rows = []
    for k in range(len(proto["centroids"])):
        m = labels == k
        share = float(m.mean())
        mean = float(scores[m].mean()) if m.any() else 0.0
        rows.append({"k": k, "share": share, "mean": mean, "term": share * mean, "n": int(m.sum()),
                     "cohort_q25": float(proto["cohort_share_q25"][k]), "cohort_q50": float(proto["cohort_share_q50"][k]),
                     "cohort_q75": float(proto["cohort_share_q75"][k])})
    return sorted(rows, key=lambda r: -r["term"])


def write_rich_report(path, slide, mask, scale, b, size0, coords, n_grid, scores, feats, years, risk, thumb, down, heat_small,
                      proto, horizon, runtime_s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    scores = np.asarray(scores, np.float64)
    labels = assign_clusters(feats, proto["centroids"])
    table = concept_table(scores, labels, proto)
    total = sum(r["term"] for r in table)
    assert abs(total - scores.mean()) < 1e-3 * max(1.0, abs(scores.mean())), "cluster terms must sum to the slide score"
    pct = 100.0 * float(np.searchsorted(proto["cohort_years"], years)) / len(proto["cohort_years"])
    depth = edge_depth(mask, b, coords, scale)
    sign = 1.0 if risk == "high" else -1.0
    n_top = max(1, len(scores) // 10)
    top_idx = np.argsort(-sign * scores)[:n_top]
    edge_all, edge_top = 100.0 * float((depth == 1).mean()), 100.0 * float((depth[top_idx] == 1).mean())
    direction = "earlier recurrence (risk-raising tissue)" if risk == "high" else "later recurrence (risk-lowering tissue)"
    raise_idx, lower_idx = np.argsort(-scores)[:6], np.argsort(scores)[:6]

    def page(title):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.955, title, fontsize=14, weight="bold")
        return fig

    def wrap_text(fig, x, y, lines, size=9.5, gap=0.0185, width=100):
        """Consecutive lines form a paragraph; an empty line separates paragraphs; lines starting with '- ' stay separate."""
        import textwrap
        paras, cur = [], []
        for line in lines:
            if not line or line.startswith("- "):
                if cur:
                    paras.append(" ".join(cur)); cur = []
                paras.append(line)
            else:
                cur.append(line)
        if cur:
            paras.append(" ".join(cur))
        for para in paras:
            for out in (textwrap.wrap(para, width) or [""]):
                fig.text(x, y, out, fontsize=size, va="top")
                y -= gap
        return y

    with PdfPages(path) as pdf:
        # page 1: the decision and the map
        fig = page("OWL: interpretable prediction of biochemical recurrence")
        fig.text(0.07, 0.925, f"Predicted time to biochemical recurrence: {years:.2f} years      Risk group: {risk.upper()}", fontsize=11)
        ax = fig.add_axes([0.07, 0.40, 0.86, 0.50])
        ax.imshow(thumb)
        ax.imshow(np.ma.masked_where(heat_small == 0, heat_small), cmap="inferno", alpha=0.55,
                  extent=(0, thumb.shape[1], thumb.shape[0], 0), interpolation="nearest")
        ax.set_title(f"Evidence for this risk group: brighter = pushes towards {direction}", fontsize=9.5)
        ax.axis("off")
        lines = [
            f"Reading. The predicted time is longer than {pct:.0f}% of the model's predictions on its training cohort, within a {horizon:.0f}-year",
            "horizon. The model only saw images and patient outcomes, with no grading system and no pattern annotations.",
            "",
            "How to read the map. Brightness ranks tissue by how strongly it supports this slide's risk group, so its meaning",
            "depends on the group: on a HIGH slide the bright tissue raises risk, and on a MEDIUM or LOW slide it lowers risk.",
            f"{len(scores)} of {n_grid} tissue tiles were analysed. Their brightness is exact; the rest is estimated from the 32 nearest",
            "analysed tiles. Page 2 shows the tiles in both directions, and page 3 splits the score by tissue cluster.",
            "",
            "Why the direction follows the group. Predicted times are capped by the 10-year horizon, and most slides sit",
            "close to it, so tissue that lowers risk has the larger effect on a medium or low prediction. Page 4 explains more.",
        ]
        if edge_top > 1.5 * edge_all and edge_top >= 10:
            lines += ["", f"Caution. {edge_top:.0f}% of the brightest analysed tiles sit at the tissue edge, against {edge_all:.0f}% of all analysed tiles.",
                      "Edge tiles hold more background and may reflect tissue processing. Check these regions before trusting them."]
        wrap_text(fig, 0.07, 0.385, lines)
        pdf.savefig(fig); plt.close(fig)

        # page 2: tiles in both directions, with their positions
        fig = page("Tiles with the largest effect on this prediction")
        fig.text(0.07, 0.93, "Numbers match the positions on the slide. These are extremes, not typical tissue.", fontsize=9.5)
        ax = fig.add_axes([0.07, 0.63, 0.86, 0.28])
        ax.imshow(thumb); ax.axis("off")
        half = size0 / 2.0
        for prefix, idx, colour in (("R", raise_idx, "#c0392b"), ("L", lower_idx, "#2471a3")):
            for j, i in enumerate(idx):
                x, y = (coords[i][0] + half) / down, (coords[i][1] + half) / down
                ax.plot(x, y, "o", ms=9, mfc="white", mec=colour, mew=1.2)
                ax.text(x, y, f"{prefix}{j + 1}", fontsize=5, ha="center", va="center", color=colour)
        for row, (prefix, idx, colour, label) in enumerate((("R", raise_idx, "#c0392b", "Raise risk most"), ("L", lower_idx, "#2471a3", "Lower risk most"))):
            base = 0.335 - row * 0.30
            fig.text(0.07, base + 0.282, label, fontsize=10, weight="bold", color=colour)
            for j, i in enumerate(idx):
                a = fig.add_axes([0.07 + (j % 3) * 0.29, base + 0.142 - (j // 3) * 0.135, 0.125, 0.125])
                a.imshow(slide.read(int(coords[i][0]), int(coords[i][1]), size0)); a.axis("off")
                a.set_title(f"{prefix}{j + 1}: {scores[i] - scores.mean():+.1f}", fontsize=7, color=colour)
        pdf.savefig(fig); plt.close(fig)

        # page 3: concept attribution
        fig = page("Which tissue clusters make up the score")
        y = wrap_text(fig, 0.07, 0.93, [
            "Tile embeddings were grouped into 16 clusters learned from training data without labels. Because the score is a mean",
            "of tile scores, it splits exactly: each cluster's term is its share of tiles times their mean score, and the terms",
            f"sum to this slide's risk score ({total:+.2f}). Typical is the cohort's median share. Clusters carry no diagnosis; naming them is for pathologist review.",
        ])
        ax = fig.add_axes([0.13, 0.585, 0.40, 0.26])
        ys = np.arange(len(table))[::-1]
        ax.barh(ys, [r["term"] for r in table], color=["#c0392b" if r["term"] > 0 else "#2471a3" for r in table])
        ax.set_yticks(ys); ax.set_yticklabels([f"P{r['k']}" for r in table], fontsize=7.5)
        ax.axvline(0, color="#555", lw=0.6); ax.tick_params(axis="x", labelsize=7.5)
        ax.set_xlabel("term in the risk score", fontsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        tx = fig.add_axes([0.56, 0.585, 0.40, 0.26]); tx.axis("off")
        rows = [[f"P{r['k']}", f"{100 * r['share']:.0f}%", f"{100 * r['cohort_q50']:.0f}%", f"{r['mean']:+.1f}"] for r in table]
        t = tx.table(cellText=rows, colLabels=["cluster", "share", "typical", "mean score"], loc="center", cellLoc="center", bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False); t.set_fontsize(7)
        chosen = [r for r in table if r["n"] >= 5 and r["term"] > 0][:3] + [r for r in reversed(table) if r["n"] >= 5 and r["term"] < 0][:3]
        fig.text(0.07, 0.53, "Tiles from this slide closest to the centre of the largest clusters", fontsize=10, weight="bold")
        for row, r in enumerate(chosen):
            m = np.nonzero(labels == r["k"])[0]
            near = m[np.argsort(((feats[m] - proto["centroids"][r["k"]]) ** 2).sum(1))[:3]]
            col, line = (0, row) if row < 3 else (1, row - 3)
            x0, y0 = 0.07 + col * 0.45, 0.37 - line * 0.16
            fig.text(x0, y0 + 0.127, f"P{r['k']}: term {r['term']:+.2f}", fontsize=8, color="#c0392b" if r["term"] > 0 else "#2471a3")
            for j, i in enumerate(near):
                a = fig.add_axes([x0 + j * 0.135, y0, 0.125, 0.125])
                a.imshow(slide.read(int(coords[i][0]), int(coords[i][1]), size0)); a.axis("off")
        pdf.savefig(fig); plt.close(fig)

        # page 4: limits
        fig = page("What this report can and cannot tell you")
        wrap_text(fig, 0.07, 0.92, [
            "What is exact", "",
            "The slide risk score is the mean of the analysed tiles' scores, so each analysed tile's contribution is known, not",
            "approximated. Cluster terms add up to the score by the same arithmetic.", "",
            "What is estimated", "",
            f"Only {len(scores)} of {n_grid} tissue tiles are analysed. Map values elsewhere are nearest-neighbour estimates. Map brightness",
            "is a rank, so it shows order within this slide, not the size of an effect or a comparison between slides.", "",
            "How to question this prediction", "",
            "- Do the bright regions show tissue a pathologist would consider relevant, or ink, artefact, background or folds?",
            "- Do the tiles on page 2 agree with the regions around them, or are they isolated extremes?",
            "- Is a large cluster term driven by real tissue, or by staining and processing? No stain normalisation is applied.", "",
            "Why brightness follows the predicted group", "",
            "The model's risk score moves about equally whether risk-raising or risk-lowering tissue is removed. Predicted",
            f"times do not: they are capped by the {horizon:.0f}-year horizon, and most slides are predicted close to it.",
            "Removing risk-lowering tissue can shorten a long prediction a lot, while removing risk-raising tissue can only",
            "lengthen it a little. The map therefore shows the evidence for this slide's group: risk-raising tissue on a HIGH",
            "slide, and risk-lowering tissue on a MEDIUM or LOW slide. Grouping MEDIUM with LOW was a choice; the challenge's",
            "automatic faithfulness test measures changes in predicted years, and this choice scores higher on it. Bright",
            "regions on two slides in different groups therefore mean opposite things.", "",
            "Limits", "",
            "These are associations learned from one training cohort, not causal effects. They are hypotheses for experts to test.",
            f"Tissue-edge tiles tend to score slightly higher across the cohort and hold more background. On this slide {edge_all:.0f}% of",
            f"analysed tiles are at the edge. Predicted years are capped by the {horizon:.0f}-year horizon, so changes near the cap look small.",
            "This is a research output from a challenge entry and is not for clinical use.", "",
            f"Slide risk score {total:+.3f}. Runtime {runtime_s:.0f} s.",
        ], size=10, gap=0.0215, width=92)
        pdf.savefig(fig); plt.close(fig)
