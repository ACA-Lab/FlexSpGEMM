"""Download SuiteSparse matrices and generate the AB right operands."""

import argparse
import csv
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import mmread, mmwrite
from scipy.sparse import coo_matrix, csr_matrix

HERE = Path(__file__).resolve().parent
TEST = HERE / "test"
RIGHT = HERE / "right"
KINDS = ("G500", "P", "TS")


def seed(*args):
    digest = hashlib.sha256("|".join(map(str, args)).encode()).digest()
    return int.from_bytes(digest[:8], "little") & (2**63 - 1)


def graph500(n, key):
    # Same edge order, 1M batches and independent permutation as AE original_ab_generator.
    scale = (n - 1).bit_length()
    vertices = 1 << scale
    perm = (
        np.random.default_rng(seed(key, "vertex_permutation"))
        .permutation(vertices)
        .astype("i4")
    )
    rng = np.random.default_rng(seed(key, "edges"))
    parts = []
    ab = 0.57 + 0.19
    for start in range(0, 16 * vertices, 1_000_000):
        count = min(1_000_000, 16 * vertices - start)
        u = np.zeros(count, dtype="i4")
        v = np.zeros_like(u)
        for bit in range(scale):
            left = rng.random(count) > ab
            right = rng.random(count) > np.where(left, 0.19 / (1 - ab), 0.57 / ab)
            u |= left.astype("i4") << bit
            v |= right.astype("i4") << bit
        u, v = perm[u], perm[v]
        keep = (u < n) & (v < n) & (u != v)
        parts.append((u[keep], v[keep]))
    rows = np.concatenate([u for u, v in parts])
    cols = np.concatenate([v for u, v in parts])
    del parts
    directed = coo_matrix(
        (np.ones(len(rows), dtype=bool), (rows, cols)), shape=(n, n)
    ).tocsr()
    return directed.maximum(directed.T)


def prolongator(a, key):
    import pyamg

    a.eliminate_zeros()
    # PyAMG uses NumPy's legacy RNG for its spectral-radius estimate.
    np.random.seed(key % 2**32)
    solver = pyamg.smoothed_aggregation_solver(
        a,
        B=np.ones((a.shape[0], 1)),
        symmetry="symmetric",
        strength="symmetric",
        aggregate="standard",
        smooth=("jacobi", {"omega": 4.0 / 3.0}),
        max_levels=2,
        max_coarse=1,
        keep=True,
    )
    return csr_matrix(solver.levels[0].P)


def right_operand(name, kind, a):
    n = a.shape[1]
    if kind == "G500":
        return graph500(n, seed(name, "SP", "graph500_induced_v1"))
    if kind == "TS":
        key = seed(name, "TS", "column_permutation_v1")
        b = a[:, np.sort(np.random.default_rng(key).permutation(n)[:128])]
    else:
        b = prolongator(a.copy(), seed(name, "AP", "pyamg_sa_v1"))
    b.eliminate_zeros()
    return b


def download(url, path):
    with TemporaryDirectory(dir=TEST) as tmp:
        archive = Path(tmp) / "matrix.tar.gz"
        subprocess.run(
            ["curl", "-fsSL", "--proto", "=https", "-o", archive, url], check=True
        )
        with tarfile.open(archive) as tar:
            member = next(
                m for m in tar if m.isfile() and Path(m.name).name == path.name
            )
            dest = Path(tmp) / path.name
            with tar.extractfile(member) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            dest.replace(path)


def catalog():
    with (HERE / "matrices.csv").open() as f:
        return {r["matrix"]: r for r in csv.DictReader(f)}


def main():
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    records = catalog()
    parser.add_argument("--names", nargs="+", choices=records, metavar="MATRIX")
    names = parser.parse_args().names or list(records)
    TEST.mkdir(exist_ok=True)
    with threadpool_limits(limits=1):
        for i, name in enumerate(names, 1):
            row = records[name]
            path = TEST / f"{name}.mtx"
            if not path.exists():
                download(row["url"], path)
            if "9" in row["figures"].split():
                RIGHT.mkdir(exist_ok=True)
                a = None
                for kind in KINDS:
                    right = RIGHT / f"{name}.{kind}.mtx"
                    if right.exists():
                        continue
                    if a is None:
                        a = mmread(path).tocsr().real
                    b = right_operand(name, kind, a)
                    with TemporaryDirectory(dir=RIGHT) as tmp:
                        out = Path(tmp) / right.name
                        mmwrite(out, b.astype(float), symmetry="general")
                        out.replace(right)
            print(f"[{i}/{len(names)}] {path.name}", flush=True)


if __name__ == "__main__":
    main()
