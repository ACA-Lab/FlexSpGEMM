"""Select the tile shape and density threshold with the released C_62 ranker."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ML_method.features import HARDWARE

BIN = ROOT / "bin"
FLEX = BIN / "flexspgemm"


SHAPES = [(m, n) for m in (8, 16, 32) for n in (8, 16, 32)]
CONFIGS = [f"{m}x{n}@{k}/8" for m, n in SHAPES for k in range(9)]
CANDIDATES = np.array(
    [[m, n, k, m * m * k // 8] for m, n in SHAPES for k in range(9)], np.float32
)
RELATIVE = (0, 1, 2, 4, 14, 15, 16, 18, 28, 29, 30)
HARDWARE_FEATURES = [
    HARDWARE[k]
    for k in (
        "fp64_tc_tflops",
        "mem_bandwidth_gbs",
        "sm_count",
        "shared_mem_per_sm_kb",
        "l2_cache_mb",
    )
]


def load_model():
    return lgb.Booster(model_file=str(Path(__file__).with_name("model.txt")))


def predict(model, features):
    """Score the 81 configurations in M, N, threshold order."""
    raw = np.asarray(features, dtype=np.float32).reshape(-1, 279)
    tiles = raw.reshape(-1, 9, 31)
    stats = tiles[:, :, RELATIVE]
    relative = stats / np.maximum(1e-12, stats.mean(axis=1, keepdims=True))
    x = np.empty((len(raw), 9, 9, 330), dtype=np.float32)
    x[:, :, :, :279] = raw[:, None, None, :]
    x[:, :, :, 279:284] = HARDWARE_FEATURES
    x[:, :, :, 284:288] = CANDIDATES.reshape(1, 9, 9, 4)
    x[:, :, :, 288:319] = tiles[:, :, None, :]
    x[:, :, :, 319:] = relative[:, :, None, :]
    scores = model.predict(x.reshape(-1, 330), num_threads=1).reshape(-1, 81)
    return np.take(CONFIGS, scores.argmax(axis=1))


def build(baselines=False, jobs=4):
    targets = [FLEX]
    if baselines:
        targets.extend([BIN / "TileSpGEMM", BIN / "spECK"])
    subprocess.run(
        ["make", "-s", f"-j{jobs}", *(p.relative_to(ROOT) for p in targets)],
        cwd=ROOT,
        check=True,
        stdout=sys.stderr,
    )


def profile(model, path, gpu, right=None, runner=subprocess.run, passes=5):
    result = runner(
        [FLEX, "--features", str(passes)],
        input=str(path) + ("\t" + str(right) if right else "") + "\n",
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
    )
    rows, nnz, extraction, *values = result.stdout.split()
    config = predict(model, values)[0]
    timings = []
    for _ in range(passes):
        start = perf_counter()
        predict(model, values)
        timings.append((perf_counter() - start) * 1000)
    return {
        "config": config,
        "n(A)": int(rows),
        "nnz(A)": int(nnz),
        "Feature Extraction": float(extraction),
        "LightGBM Inference": np.median(timings),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="Square Matrix Market file or directory"
    )
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    files = sorted(args.path.glob("*.mtx")) if args.path.is_dir() else [args.path]
    build()
    model = load_model()
    for path in files:
        print(path.name, profile(model, path, args.gpu)["config"], flush=True)


if __name__ == "__main__":
    main()
