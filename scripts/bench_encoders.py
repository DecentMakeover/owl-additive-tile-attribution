#!/usr/bin/env python3
"""OWL encoder + tile-decode throughput benchmark (native).

GPU part: per encoder, fp16 forward throughput on random 224/448 inputs (content does not change compute),
  batch sweep, plus analytic GFLOPs/tile -> projected T4 minutes for the p50/p90/max case tile counts.
CPU part: real JPEG tile decode from the largest slide at 20x (448 L0 px -> 224) and 10x (224 L1 px),
  tiles/s for 1 and 8 threads (GC T4 instance has ~8 vCPU).
Models load from the local HF cache only (HF_HUB_OFFLINE=1). Writes results/bench_encoders.json and
prints one JSON summary line.
"""
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import tifffile
import timm
import torch
import zarr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "bench_encoders.json")
T4_EFFECTIVE_TFLOPS = (15.0, 25.0)  # achieved fp16 ViT inference on T4 (peak 65 tensor), pessimistic..optimistic


HUB = os.path.expanduser("~/.cache/huggingface/hub")
REVISIONS = {  # pinned in scripts/download_encoders.py / MODEL_LOCATIONS.json
    "owkin/phikon-v2": "2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd",
    "MahmoodLab/UNI2-h": "d517a8dd47902dd7c308b3c36f63bce47e7b9a43",
    "MahmoodLab/TITAN": "dac6773d9961cfc75503440676ff157a2c6e8d2e",
    "paige-ai/Virchow2": "3158645804b69e3f3bc4439d4116edddf0840a72",
    "bioptimus/H-optimus-0": "b145cc1e6c6b30d3251aa8b1f844e6974188a743",
}


def snapshot(repo):
    """Local pinned snapshot dir (offline, like /opt/ml/model in the container)."""
    return os.path.join(HUB, f"models--{repo.replace('/', '--')}", "snapshots", REVISIONS[repo])


def timm_local(repo, **kwargs):
    d = snapshot(repo)
    cfg = json.load(open(os.path.join(d, "config.json")))
    weights = next(os.path.join(d, f) for f in ("model.safetensors", "pytorch_model.bin") if os.path.exists(os.path.join(d, f)))
    args = {**(cfg.get("model_args") or {}), **kwargs}
    pcfg = cfg.get("pretrained_cfg") or {}
    keep = ("input_size", "mean", "std", "crop_pct", "interpolation")  # not custom_load etc. (would switch loaders)
    overlay = {**{k: pcfg[k] for k in keep if k in pcfg}, "file": weights}
    return timm.create_model(cfg["architecture"], pretrained=True, pretrained_cfg_overlay=overlay, **args)


def load(name):
    if name == "phikon-v2":
        from transformers import AutoModel
        m = AutoModel.from_pretrained(snapshot("owkin/phikon-v2"))
        return (lambda x: m(pixel_values=x).last_hidden_state[:, 0]), m, 224
    if name == "uni2-h":
        m = timm_local("MahmoodLab/UNI2-h", img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                       embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
                       mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        return m, m, 224
    if name == "virchow2":
        m = timm_local("paige-ai/Virchow2", mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
        return m, m, 224
    if name == "h-optimus-0":
        m = timm_local("bioptimus/H-optimus-0", init_values=1e-5, dynamic_img_size=False)
        return m, m, 224
    if name == "conch-v1.5":
        from transformers import AutoModel
        # Load TITAN's self-contained conch_v1_5.py directly (no transformers dynamic-module cache).
        import importlib.util
        from types import SimpleNamespace
        import huggingface_hub
        d = snapshot("MahmoodLab/TITAN")
        spec = importlib.util.spec_from_file_location("owl_conch_v1_5", os.path.join(d, "conch_v1_5.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        conch_cfg = SimpleNamespace(**json.load(open(os.path.join(d, "config.json")))["conch_config"])
        # build_conch() calls hf_hub_download("MahmoodLab/TITAN", ...) unpinned; serve the pinned local file instead
        orig = huggingface_hub.hf_hub_download
        huggingface_hub.hf_hub_download = lambda repo, filename, **kw: (
            os.path.join(snapshot(repo), filename) if repo == "MahmoodLab/TITAN" else orig(repo, filename=filename, **kw))
        try:
            conch, _ = mod.build_conch(conch_cfg)
        finally:
            huggingface_hub.hf_hub_download = orig
        return conch, conch, 448
    raise ValueError(name)


def gflops_per_tile(fwd, res):
    """Counted with torch's FlopCounterMode on one fp16 tile (matmuls/convs/attention)."""
    from torch.utils.flop_counter import FlopCounterMode
    with torch.inference_mode(False), torch.enable_grad():  # its module tracker needs an autograd graph
        x = torch.randn(1, 3, res, res, device="cuda", dtype=torch.float16)
        with FlopCounterMode(display=False) as fc:
            fwd(x)
    return fc.get_total_flops() / 1e9


@torch.inference_mode()
def bench_encoder(name):
    fwd, model, res = load(name)
    model = model.eval().cuda().half()
    out = {"encoder": name, "input_px": res}
    n_params = sum(p.numel() for p in model.parameters())
    try:
        gf, how = gflops_per_tile(fwd, res), "flop_counter"
    except Exception:  # noqa: BLE001
        gf, how = 2 * n_params * ((res // 14) ** 2 + 1) / 1e9, "2*params*tokens"
    out.update({"params_m": round(n_params / 1e6, 1), "gflops_per_tile_est": round(gf, 1), "gflops_method": how})
    best = 0.0
    for bs in (32, 64, 128):
        x = torch.randn(bs, 3, res, res, device="cuda", dtype=torch.float16)
        try:
            for _ in range(3):
                fwd(x)
            torch.cuda.synchronize()
            n, t0 = 0, time.time()
            while time.time() - t0 < 20:
                y = fwd(x)
                n += bs
            torch.cuda.synchronize()
            tps = n / (time.time() - t0)
            out[f"tiles_per_s_bs{bs}"] = round(tps, 1)
            best = max(best, tps)
        except torch.OutOfMemoryError:
            out[f"tiles_per_s_bs{bs}"] = "oom"
            torch.cuda.empty_cache()
    out["feat_dim"] = int(y.shape[-1]) if y.ndim == 2 else list(y.shape)
    out["gb10_tiles_per_s"] = round(best, 1)
    out["gb10_effective_tflops"] = round(best * gf / 1e3, 1)
    del model
    torch.cuda.empty_cache()
    return out


def decode_bench(case, n_tiles=512):
    path = os.path.join(ROOT, "data/raw/images", f"{case}.tif")
    coords = np.load(os.path.join(ROOT, "data/derived/tiles", f"{case}.npz"))
    store = tifffile.imread(path, aszarr=True)
    z = zarr.open(store, mode="r")
    res = {}
    for mag, level, size, key in (("20x", "0", 448, "coords_20x"), ("10x", "1", 224, "coords_10x")):
        arr = z[level]
        div = 1 if level == "0" else 4
        c = coords[key]
        sel = c[np.random.default_rng(0).choice(len(c), min(n_tiles, len(c)), replace=False)]

        def read(xy):
            x, y = int(xy[0]) // div, int(xy[1]) // div
            t = arr[y:y + size, x:x + size, :3]
            return t[::2, ::2] if size == 448 else t  # cheap 2x downsample for timing (real pipeline: area resize)

        for threads in (1, 8):
            t0 = time.time()
            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(read, sel))
            res[f"{mag}_tiles_per_s_{threads}thr"] = round(len(sel) / (time.time() - t0), 1)
    store.close()
    return res


def main():
    encoders = sys.argv[1:] or ["phikon-v2", "uni2-h", "virchow2", "h-optimus-0", "conch-v1.5"]
    with open(os.path.join(ROOT, "data/derived/tiles/summary.csv")) as f:
        rows = list(csv.DictReader(f))
    n20 = np.array([int(r["n_20x"]) for r in rows]); n10 = np.array([int(r["n_10x"]) for r in rows])
    counts = {"20x": {"p50": int(np.median(n20)), "p90": int(np.percentile(n20, 90)), "max": int(n20.max())},
              "10x": {"p50": int(np.median(n10)), "p90": int(np.percentile(n10, 90)), "max": int(n10.max())}}
    largest = max(rows, key=lambda r: int(r["n_20x"]))["case_id"]
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "tile_counts": counts,
              "decode_case": largest, "decode": decode_bench(largest), "encoders": []}
    for name in encoders:
        try:
            r = bench_encoder(name)
            gf = r["gflops_per_tile_est"]
            for mag in ("20x", "10x"):
                for q, n in counts[mag].items():
                    lo, hi = (n * gf / (tf * 1e3) / 60 for tf in reversed(T4_EFFECTIVE_TFLOPS))
                    r[f"t4_min_{mag}_{q}"] = [round(lo, 1), round(hi, 1)]
        except Exception as e:  # noqa: BLE001
            r = {"encoder": name, "error": f"{type(e).__name__}: {str(e)[:300]}"}
        report["encoders"].append(r)
        print(json.dumps(r), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)
    ok = [r for r in report["encoders"] if "error" not in r]
    print(json.dumps({"result": "bench_encoders", "out": OUT, "ok": [r["encoder"] for r in ok],
                      "failed": [r["encoder"] for r in report["encoders"] if "error" in r],
                      "decode": report["decode"]}))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
