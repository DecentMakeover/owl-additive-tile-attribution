#!/usr/bin/env python3
"""Tile-feature extraction for OWL. Resumable and time-bounded.

  extract_features.py --encoder uni2-h --grid 10x --read-level 1 --max-tiles 8000 --time-budget 3300

Per case: tissue tile grid from data/derived/tiles/<case>.npz (grid "20x" = 448 L0 px boxes, "10x" = 896),
deterministic subsample to --max-tiles, read each box from pyramid level 0 or 1 (level 1 = 4x down), resize on
GPU (antialiased) to the encoder input, normalise, encode in fp16. Writes
data/derived/features/<encoder>_<grid>_L<level>_k<max>/<case>.npz  (feats float16 [N, D], coords int32 [N, 2] L0).
Skips cases already written; stops before --time-budget. Prints one JSON summary line.
"""
import argparse
import hashlib
import json
import os
import queue
import sys
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
import zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_encoders import load  # noqa: E402  (offline, pinned loaders)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID_L0 = {"20x": 448, "10x": 896}
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
NORM = {"h-optimus-0": ((0.707223, 0.578729, 0.703617), (0.211883, 0.230117, 0.177517))}


def embed_fn(name, fwd):
    if name == "virchow2":  # model card: concat(class token, mean of patch tokens after 1 cls + 4 register tokens)
        return lambda x: (lambda t: torch.cat([t[:, 0], t[:, 5:].mean(1)], dim=-1))(fwd(x))
    return fwd


def select(coords, k, case):
    if len(coords) <= k:
        return coords
    seed = int(hashlib.sha256(case.encode()).hexdigest()[:8], 16)
    idx = np.sort(np.random.default_rng(seed).choice(len(coords), k, replace=False))
    return coords[idx]


def reader(case, coords, grid, level, batch, q, threads=8):
    """Producer: decode tiles with a thread pool, push uint8 batches [B, S, S, 3] + coords."""
    store = tifffile.imread(os.path.join(ROOT, "data/raw/images", f"{case}.tif"), aszarr=True)
    arr = zarr.open(store, mode="r")[str(level)]
    div = 4 ** level
    size = GRID_L0[grid] // div

    def read(xy):
        x, y = int(xy[0]) // div, int(xy[1]) // div
        t = np.asarray(arr[y:y + size, x:x + size, :3])
        if t.shape[:2] != (size, size):  # clip at slide edge
            t = np.pad(t, ((0, size - t.shape[0]), (0, size - t.shape[1]), (0, 0)), constant_values=255)
        return t

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(threads) as ex:
        for i in range(0, len(coords), batch):
            c = coords[i:i + batch]
            q.put((np.stack(list(ex.map(read, c))), c))
    q.put(None)
    store.close()


@torch.inference_mode()
def encode_case(case, enc, res, mean, std, args, dev, dtype):
    tiles = np.load(os.path.join(ROOT, "data/derived/tiles", f"{case}.npz"))[f"coords_{args.grid}"]
    coords = select(tiles, args.max_tiles, case)
    q = queue.Queue(maxsize=4)
    t = threading.Thread(target=reader, args=(case, coords, args.grid, args.read_level, args.batch, q), daemon=True)
    t.start()
    feats, out_coords = [], []
    while (item := q.get()) is not None:
        x, c = item
        x = torch.from_numpy(x).to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
        if x.shape[-1] != res:
            x = F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
        x = ((x - mean) / std).to(dtype)
        feats.append(enc(x).float().cpu())
        out_coords.append(c)
    t.join()
    return torch.cat(feats).half().numpy(), np.concatenate(out_coords).astype(np.int32), len(tiles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--grid", choices=GRID_L0, default="10x")
    ap.add_argument("--read-level", type=int, choices=(0, 1), default=1)
    ap.add_argument("--max-tiles", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--time-budget", type=float, default=3300, help="seconds; stop before starting a case past this")
    ap.add_argument("--cases", nargs="*", help="default: all cases with tile grids")
    ap.add_argument("--device", default="cuda", help="cuda (fp16) or cpu (fp32, for smoke tests)")
    args = ap.parse_args()
    t_start = time.time()

    out_dir = os.path.join(ROOT, "data/derived/features", f"{args.encoder}_{args.grid}_L{args.read_level}_k{args.max_tiles}")
    os.makedirs(out_dir, exist_ok=True)
    cases = args.cases or sorted(f[:-4] for f in os.listdir(os.path.join(ROOT, "data/derived/tiles")) if f.endswith(".npz"))
    todo = [c for c in cases if not os.path.exists(os.path.join(out_dir, f"{c}.npz"))]

    fwd, model, res = load(args.encoder)
    dev = torch.device(args.device)
    dtype = torch.float16 if dev.type == "cuda" else torch.float32
    model.eval().to(dev, dtype)
    enc = embed_fn(args.encoder, fwd)
    m, s = NORM.get(args.encoder, IMAGENET)
    mean = torch.tensor(m, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(s, device=dev).view(1, 3, 1, 1)

    done, per_case = [], []
    for case in todo:
        avg = np.mean(per_case) if per_case else 120.0
        if time.time() - t_start + 1.5 * avg > args.time_budget:
            break
        t0 = time.time()
        feats, coords, n_grid = encode_case(case, enc, res, mean, std, args, dev, dtype)
        tmp = os.path.join(out_dir, f".{case}.tmp.npz")
        np.savez(tmp, feats=feats, coords=coords, n_grid=n_grid, encoder=args.encoder, grid=args.grid,
                 read_level=args.read_level, input_px=res)
        os.replace(tmp, os.path.join(out_dir, f"{case}.npz"))
        per_case.append(time.time() - t0)
        done.append(case)
        print(json.dumps({"case": case, "tiles": int(len(coords)), "grid_tiles": int(n_grid), "dim": int(feats.shape[1]),
                          "secs": round(per_case[-1], 1), "tiles_per_s": round(len(coords) / per_case[-1], 1)}), flush=True)

    remaining = len(todo) - len(done)
    print(json.dumps({"result": "extract_features", "out_dir": out_dir, "done_now": len(done), "remaining": remaining,
                      "total_cases": len(cases), "secs": round(time.time() - t_start),
                      "mean_case_secs": round(float(np.mean(per_case)), 1) if per_case else None}))


if __name__ == "__main__":
    main()
