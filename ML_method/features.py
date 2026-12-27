"""Matrix features and hardware parameters for tile selection."""

import argparse
import ctypes as ct
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from data.download import catalog

# NVIDIA A100-SXM4-80GB
HARDWARE = {
    "mem_bandwidth_gbs": 2039,
    "sm_count": 108,
    "l2_cache_mb": 40,
    "shared_mem_per_sm_kb": 164,
    "fp64_tc_tflops": 19.5,
}

# Preserve the feature order used in the LLM prompt.
SHAPES = [
    (8, 8),
    (16, 8),
    (8, 16),
    (16, 16),
    (16, 32),
    (32, 16),
    (32, 32),
    (8, 32),
    (32, 8),
]


def feature_names():
    names = ["rows", "cols", "nnz", "density", "avg_nnz_per_row"]
    tile = [
        "numtile",
        "tile_density",
        *(f"nnz_per_tile_{k}" for k in ("avg", "max", "min", "std", "cv")),
        "tile_fill_avg",
        "tile_fill_max",
        *(f"tiles_per_row_{k}" for k in ("avg", "max", "min", "std", "cv")),
        "empty_row_ratio",
        *(
            f"hist_{k}"
            for k in ("1", "2_4", "4_8", "8_16", "16_32", "32_64", "64_128", "128_plus")
        ),
    ]
    product = [
        "sml",
        "lrg",
        "dns",
        "ful",
        "numblkC",
        "total_flops",
        "avg_matchedcnt",
        "max_matchedcnt",
        "max_flops_per_tile",
    ]
    names.extend(
        f"{prefix}_{m}_{n}_{k}"
        for prefix in ("p9", "p9_AT")
        for m, n in SHAPES
        for k in tile
    )
    names.extend(f"pC_m{m}_{k}" for m in (8, 16, 32) for k in product)
    return names


ROOT = Path(__file__).resolve().parents[1]
INFERENCE = ROOT / "build/inference.so"


@lru_cache(maxsize=1)
def inference_library():
    lib = ct.CDLL(str(INFERENCE))
    common = [ct.c_int, ct.c_void_p]
    lib.lightgbm.argtypes = (
        common
        + [ct.c_int, ct.c_void_p]
        + [ct.c_int] * 2
        + [ct.c_char_p] * 2
        + [ct.c_void_p] * 6
    )
    lib.svm.argtypes = common + [ct.c_int] * 4 + [ct.c_double] + [ct.c_void_p] * 11
    lib.prompt.argtypes = [ct.c_int, ct.c_char_p] + [ct.c_void_p] * 5
    lib.lightgbm.restype = lib.svm.restype = lib.prompt.restype = ct.c_char_p
    return lib


def gpu_predict(method, gpu, samples, dimensions, arrays):
    labels = np.empty(samples, dtype=np.int32)
    fn = getattr(inference_library(), method)
    inputs = [np.ascontiguousarray(a) for a in arrays]
    error = fn(
        gpu,
        ct.c_void_p(labels.ctypes.data),
        *dimensions,
        *(ct.c_void_p(a.ctypes.data) for a in inputs),
    )
    if error:
        raise RuntimeError(error.decode())
    return labels


def run(predict):
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", choices=catalog(), metavar="MATRIX")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    names = args.names or [
        name for name, row in catalog().items() if "8" in row["figures"].split()
    ]
    subprocess.run(
        ["make", "-s", str(INFERENCE.relative_to(ROOT))], cwd=ROOT, check=True
    )
    for name, choice in zip(names, predict(names, gpu=args.gpu)):
        print(name, choice, flush=True)
