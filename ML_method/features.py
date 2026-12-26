"""Matrix features and hardware parameters for tile selection."""

import argparse

import numpy as np
from scipy.io import mmread
from scipy.sparse import csr_matrix

from data.download import TEST, catalog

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


def stats(prefix, x):
    avg, std = x.mean(), x.std()
    return {
        prefix + "_avg": round(avg, 4),
        prefix + "_max": x.max(),
        prefix + "_min": x.min(),
        prefix + "_std": round(std, 4),
        prefix + "_cv": round(std / avg, 4),
    }


def tile_stats(tiles, capacity):
    counts = tiles.data
    rows = np.diff(tiles.indptr)
    hist = np.histogram(counts, [1, 2, 4, 8, 16, 32, 64, 128, np.inf])[0]
    bins = ["1", "2_4", "4_8", "8_16", "16_32", "32_64", "64_128", "128_plus"]
    return dict(
        numtile=tiles.nnz,
        tile_density=round(tiles.nnz / np.prod(tiles.shape), 6),
        **stats("nnz_per_tile", counts),
        tile_fill_avg=round(counts.mean() / capacity, 6),
        tile_fill_max=round(counts.max() / capacity, 6),
        **stats("tiles_per_row", rows),
        empty_row_ratio=round(np.mean(rows == 0), 6),
        **{"hist_" + k: v for k, v in zip(bins, hist)},
    )


def product_stats(tiles, m):
    capacity = m * m
    total = tiles.sum(axis=0) @ tiles.sum(axis=1)
    weights = tiles.copy()
    weights.data = tiles.data.astype(np.float32)
    work = (weights @ weights).data
    empty = capacity * np.exp(-work / (m * capacity))
    full = np.count_nonzero(empty < capacity / 16)
    dense = np.count_nonzero(empty < capacity / 8) - full
    large = np.count_nonzero(empty < capacity * 7 / 8) - dense - full
    pattern = tiles.copy()
    pattern.data.fill(1)
    matches = (pattern @ pattern).data
    return {
        "sml": 0,
        "lrg": large,
        "dns": dense,
        "ful": full,
        "numblkC": len(work),
        "total_flops": total.item(),
        "avg_matchedcnt": float(f"{np.float32(matches.mean()):.2f}"),
        "max_matchedcnt": matches.max(),
        "max_flops_per_tile": work.max(),
    }


def aggregate(a, m, n, values):
    shape = ((a.shape[0] + m - 1) // m, (a.shape[1] + n - 1) // n)
    row, col = a.row // m, a.col // n
    tiles = csr_matrix((values, (row, col)), shape=shape)
    if m == n:
        # Reproduce the checkpoint probe's first-encounter order for FP32 accumulation.
        _, first = np.unique(row.astype(np.int64) * shape[1] + col, return_index=True)
        order = first.argsort()
        tiles = csr_matrix(
            (tiles.data[order], tiles.indices[order], tiles.indptr), shape=shape
        )
    return tiles


def features(name):
    a = mmread(TEST / f"{name}.mtx").tocsr().tocoo()
    rows, cols = a.shape
    result = {
        "rows": rows,
        "cols": cols,
        "nnz": a.nnz,
        "density": float(f"{a.nnz / (rows * cols):.6e}"),
        "avg_nnz_per_row": round(a.nnz / rows, 2),
    }
    base = aggregate(a, 8, 8, np.ones(a.nnz, np.int32))
    del a
    blocks = {}
    for m, n in SHAPES:
        tiles = (
            base if m == n == 8 else aggregate(base.tocoo(), m // 8, n // 8, base.data)
        )
        blocks[f"p9_{m}_{n}"] = tile_stats(tiles, m * n)
        blocks[f"p9_AT_{n}_{m}"] = tile_stats(tiles.T.tocsr(), m * n)
        if m == n:
            blocks[f"pC_m{m}"] = product_stats(tiles, m)
    for prefix in ("p9", "p9_AT"):
        for m, n in SHAPES:
            key = f"{prefix}_{m}_{n}"
            result.update({key + "_" + k: float(v) for k, v in blocks[key].items()})
    for m in (8, 16, 32):
        result.update(
            {f"pC_m{m}_" + k: float(v) for k, v in blocks[f"pC_m{m}"].items()}
        )
    result.update(HARDWARE)
    return result


def run(predict):
    parser = argparse.ArgumentParser()
    parser.add_argument("--names", nargs="+", choices=catalog(), metavar="MATRIX")
    names = parser.parse_args().names or [
        name for name, row in catalog().items() if "8" in row["figures"].split()
    ]
    for name, choice in zip(names, predict([features(name) for name in names])):
        print(name, choice, flush=True)
