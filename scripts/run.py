"""CUDA measurements. One worker per device. Sum disjoint A row slabs per pass."""

import argparse
import logging
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
from scipy.io import mmread, mmwrite

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.download import KINDS, RIGHT, TEST, catalog
from ML_method.LightGBM.run import (
    BIN,
    CONFIGS,
    FLEX,
    SHAPES,
    build,
    load_model,
    profile,
)

log = logging.getLogger("FlexSpGEMM")
BASELINES = ["cuSPARSE", "spECK", "TileSpGEMM"]


class RawLog:
    def __init__(self, folder, method, case):
        self.path = folder / method / f"{case}.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.profile_log = None

    def reuse(self, folder):
        dest = folder / self.path.parent.name / self.path.name
        if dest != self.path:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if self.profile_log is None:
                shutil.copyfile(self.path, dest)
            else:
                dest.write_bytes(self.profile_log)

    def __call__(
        self, cmd, *, input="", env=None, check=True, stdout=subprocess.PIPE, **kwargs
    ):
        with self.path.open("a") as f:
            if env:
                for key in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS"):
                    if key in env:
                        print(f"{key}={env[key]}", file=f)
            print("$", shlex.join(map(str, cmd)), file=f)
            print("[stdin]", input, sep="\n", file=f, flush=True)
            result = subprocess.run(
                cmd,
                input=input,
                env=env,
                stdout=stdout,
                stderr=subprocess.PIPE,
                check=False,
                **kwargs,
            )
            print(
                "[stdout]",
                result.stdout,
                "[stderr]",
                result.stderr,
                f"[exit] {result.returncode}",
                sep="\n",
                file=f,
            )
        if check:
            result.check_returncode()
        return result


def baseline(gpu, raw, method, name, kind, count, passes):
    binary = FLEX if method == "cuSPARSE" else BIN / method
    a, b = operands(name, kind)
    if method == "cuSPARSE":
        args, data = ["--cusparse"], f"{a} {b}\n"
    else:
        flags = ["-d", "0", "-aat", "0"] if method == "TileSpGEMM" else []
        args, data = flags + ([a] if a == b else [a, b]), ""
    times = []
    warmups = 0 if kind == "AA" else 1
    for i in range(-warmups, passes):
        with raw.path.open("a") as f:
            print("[warm-up]" if i < 0 else f"[pass {i + 1}]", file=f)
        result = run_binary(raw, binary, gpu, data, args, threads=8)
        if result.returncode or "[NOT PASSED]" in result.stdout:
            log.warning(
                "%s %s %s failed (exit %d) %s",
                method,
                name,
                kind,
                result.returncode,
                result.stdout[-500:],
            )
            return np.nan
        _, nnz, ms = next(
            line.split()
            for line in result.stdout.splitlines()
            if line.startswith("BASELINE ")
        )
        if int(nnz) != count:
            log.warning(
                "%s %s %s nnz(C) %s, expected %s", method, name, kind, nnz, count
            )
            return np.nan
        if i >= 0:
            times.append(float(ms))
    log.info("%s %s %s runtime (ms) %s", method, name, kind, times)
    return median(times)


def cut(left, count, root):
    if count == 1:
        return [left]
    # Keep row partitions aligned for all nine tile shapes.
    a = mmread(left).tocsr()
    bounds = [32 * (i * a.shape[0] // (32 * count)) for i in range(count)] + [
        a.shape[0]
    ]
    files = []
    for lo, hi in pairwise(bounds):
        path = Path(root) / f"{lo}_{hi}.mtx"
        mmwrite(path, a[lo:hi], symmetry="general")
        files.append(path)
    return files


def config(value):
    tile, tau = value.split("@")
    return (*map(int, tile.split("x")), int(tau.split("/")[0]))


def operands(matrix, kind):
    a = (TEST / f"{matrix}.mtx").relative_to(ROOT)
    b = a if kind == "AA" else (RIGHT / f"{matrix}.{kind}.mtx").relative_to(ROOT)
    return a, b


def run_binary(raw, binary, gpu, lines, args, threads):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(threads))
    result = raw(
        [binary, *args],
        cwd=ROOT,
        env=env,
        input=lines,
        text=True,
        check=False,
    )
    if result.stderr:
        log.warning("%s %s", binary.name, result.stderr.strip())
    return result


def execute(raw, binary, gpu, lines="", args=(), threads=1):
    result = run_binary(raw, binary, gpu, lines, args, threads)
    result.check_returncode()
    return result.stdout.splitlines()


class DeviceStudy:
    def __init__(self, args):
        self.args = args
        self.slabs = {
            (k, m, n): count
            for k, row in catalog().items()
            for (m, n), count in zip(
                SHAPES, map(int, row["slabs"].split()), strict=True
            )
        }
        self.done = {}
        self.raw = {}

    def archive(self, key, method, case):
        if key in self.raw:
            self.raw[key].reuse(self.folder)
        else:
            self.raw[key] = RawLog(self.folder, method, case)
        return self.raw[key]

    def jobs(self, requests, fn):
        # Reuse identical requests only inside one run.
        for k in requests:
            mode = k[0]
            if mode in BASELINES:
                method, case = mode, f"{k[1]}_{k[2]}"
            elif mode in ("convert", "tile_time"):
                method, case = (
                    ("FlexSpGEMM" if mode == "convert" else "TileSpGEMM"),
                    f"{k[1]}_convert",
                )
            else:
                _, m, n, name, kind, _ = k
                method = {
                    "run": "FlexSpGEMM",
                    "grid": "FlexSpGEMM",
                    "cuda": "CUDA",
                    "tensor": "Tensor",
                }[mode]
                case = f"{name}_{kind}"
                if mode != "run":
                    case += f"_{m}x{n}"
            self.archive(k, method, case)
        todo = list(dict.fromkeys(k for k in requests if k not in self.done))
        if len(todo) < len(requests):
            log.info("Reusing %d measurements", len(requests) - len(todo))
        if not todo:
            return [self.done[k] for k in requests]

        def worker(gpu, queue):
            for i, k in enumerate(queue, 1):
                log.info("GPU %d [%d/%d] %s", gpu, i, len(queue), " ".join(map(str, k)))
                result = fn(gpu, self.raw[k], *k)
                self.done[k] = result

        cards = self.args.gpus
        with ThreadPoolExecutor(len(cards)) as pool:
            pending = [
                pool.submit(worker, g, todo[i :: len(cards)])
                for i, g in enumerate(cards)
            ]
            for item in pending:
                item.result()
        return [self.done[k] for k in requests]

    def bench(self, gpu, raw, mode, m, n, name, kind, tau):
        a, b = operands(name, kind)
        count = int(self.slabs[name, m, n]) if kind == "AA" else 1
        sweep = mode == "grid"
        passes = self.passes
        # Relative paths also support spaces in the project root.
        with TemporaryDirectory() as tmp:
            left = cut(ROOT / a, count, tmp)
            lines = "".join(
                f"{os.path.relpath(p, ROOT)} {b}" + ("" if sweep else f" {tau}") + "\n"
                for p in left
            )
            args = ["--tile", str(m), str(n), "--" + mode]
            if kind != "AA":
                args.append("--warmup")
            with raw.path.open("a") as f:
                print(f"[{passes} passes, {count} row partitions per pass]", file=f)
            output = execute(raw, FLEX, gpu, lines * passes, args)
        marker = "AB_RESULT " if sweep else "RESULT "
        records = [
            list(map(float, l.split()[1:])) for l in output if l.startswith(marker)
        ]
        totals = np.array(records).reshape(passes, count, -1).sum(axis=1)
        if sweep:
            log.info("%s %dx%d runtime (ms) %s", name, m, n, totals.tolist())
            return np.median(totals, axis=0).tolist()
        log.info("%s %s runtime (ms) %s", name, kind, totals[:, 2].tolist())
        products, nnz = map(int, totals[0, :2])
        ms = median(totals[:, 2])
        return ms, 2e-6 * products / ms, products, nnz

    def selected(self, df):
        keys = []
        for row in df.itertuples():
            m, n, t = config(row.config)
            keys.append((getattr(row, "exe", "run"), m, n, row.matrix, row.kind, t))
        return pd.DataFrame(
            self.jobs(keys, self.bench),
            index=df.index,
            columns=["ms", "GFLOPS", "products", "nnz_C"],
        )

    def grid(self, names, shapes):
        keys = [("grid", m, n, name, "AA", 0) for m, n in shapes for name in names]
        result = np.array(self.jobs(keys, self.bench))
        return (
            result.reshape(len(shapes), len(names), 9)
            .transpose(1, 0, 2)
            .reshape(len(names), -1)
        )

    def conversion(self, df):
        def measure(gpu, raw, mode, name, m=None, n=None):
            a, _ = operands(name, "AA")
            if mode == "tile_time":
                times = [
                    float(
                        execute(
                            raw,
                            BIN / "TileSpGEMM",
                            gpu,
                            args=["--convert", a],
                            threads=8,
                        )[-1].split(",")[-1]
                    )
                    for _ in range(self.passes)
                ]
            else:
                lines = execute(
                    raw, FLEX, gpu, f"{a}\n", ["--tile", str(m), str(n), "--convert"]
                )
                line = next(s for s in lines if s.startswith("CONVERT "))
                times = list(map(float, line.split()[1:]))
            log.info("%s %s Format Conversion (ms) %s", mode, name, times)
            return median(times)

        keys = [("convert", r.matrix, *config(r.config)[:2]) for r in df.itertuples()]
        ours = self.jobs(keys, measure)
        tile = (
            self.jobs([("tile_time", x) for x in df.matrix], measure)
            if self.args.baselines
            else None
        )
        return ours, tile

    def compare(self, df, methods):
        keys = [
            (method, r.matrix, r.kind, int(r.nnz_C), self.passes)
            for r in df.itertuples()
            for method in methods
        ]
        times = np.asarray(self.jobs(keys, baseline)).reshape(len(df), len(methods))
        return pd.DataFrame(times, index=df.index, columns=methods)


FIGURES = (6, 7, 8, 9, 12, 13, 15)


def tasks(figure, names):
    rows = []
    group = 8 if figure == 15 else figure
    for name, r in catalog().items():
        if names and name not in names:
            continue
        if group in (6, 8, 9, 13) and str(group) not in r["figures"].split():
            continue
        for kind in KINDS if figure == 9 else ("AA",):
            rows.append((name, kind))
    if group in (8, 9):
        order = [
            "m_t1",
            "pdb1HYS",
            "ship_001",
            "x104",
            "torso1",
            "nd24k",
            "af_shell10",
            "human_gene2",
            "case39",
            "pkustk12",
            "gupta3",
            "TSOPF_FS_b300_c2",
        ]
        rows.sort(key=lambda pair: order.index(pair[0]))
    if figure == 13:
        rows.sort(key=lambda pair: ["human_gene2", "nd24k", "gupta3"].index(pair[0]))
    return rows


def ablation(df):
    variants = []
    for label, exe, tau in [
        ("Base", "cuda", 8),
        ("AT+C", "cuda", 8),
        ("AT+T", "tensor", 0),
        ("FlexSpGEMM", "run", None),
    ]:
        part = df.assign(variant=label, exe=exe)
        if tau is not None:
            tile = "16x16" if label == "Base" else df.config.str.split("@").str[0]
            part["config"] = tile + f"@{tau}/8"
        variants.append(part)
    return pd.concat(variants, ignore_index=True)


def accuracy(df, device):
    from ML_method.features import features
    from ML_method.LLM.run import predict as llm
    from ML_method.SVM.run import predict as svm

    samples = []
    for name in df.matrix:
        log.info("Feature Extraction %s", name)
        samples.append(features(name))
    llm_log = RawLog(device.folder, "LLM", "predictions")
    with llm_log.path.open("w") as f, redirect_stdout(f), redirect_stderr(f):
        predictions = list(llm(samples, device.args.gpus[0]))
        for name, choice in zip(df.matrix, predictions):
            print(name, choice)
    choices = {
        "LightGBM": df.config,
        "LLM": predictions,
        "SVM": list(svm(samples, runner=RawLog(device.folder, "SVM", "predictions"))),
    }
    for method, configs in choices.items():
        log.info("%s %s", method, dict(zip(df.matrix, configs)))
    grid = device.grid(df.matrix, SHAPES)
    out = pd.DataFrame({"Matrix": df.matrix})
    for method, predictions in choices.items():
        actual = grid[np.arange(len(df)), [CONFIGS.index(c) for c in predictions]]
        out[method] = 100 * grid.min(axis=1) / actual
    return out


def preprocessing(df, device):
    df["Format Conversion"], tile = device.conversion(df)
    stages = ["Feature Extraction", "LightGBM Inference", "Format Conversion"]
    pre = "Pre-processing Time (ms)"
    runtime = "runtime (ms)"
    out = pd.DataFrame(
        {"Matrix": df.matrix, "Method": "FlexSpGEMM", pre: df[stages].sum(axis=1)}
    )
    for stage in stages:
        out[stage + " (%)"] = 100 * df[stage] / out[pre]
    subset = df[
        df.matrix.isin(["torso1", "nd24k", "gupta3", "human_gene2", "TSOPF_FS_b300_c2"])
    ]
    measured = device.selected(subset)
    out[runtime] = measured.ms
    if tile is not None:
        times = device.compare(subset.join(measured), ["spECK", "TileSpGEMM"])
        other = pd.DataFrame(
            {
                "Matrix": df.matrix,
                "Method": "TileSpGEMM",
                pre: tile,
                runtime: times.TileSpGEMM,
            }
        )
        speck = pd.DataFrame(
            {"Matrix": subset.matrix, "Method": "spECK", pre: 0, runtime: times.spECK}
        )
        order = other.sort_values(pre).Matrix
        out = pd.concat([out, other, speck], ignore_index=True)
        out = out.sort_values(
            "Matrix", key=lambda x: pd.Categorical(x, order, ordered=True)
        )
    out["End-to-end Latency (ms)"] = out[pre] + out[runtime].astype(float)
    return out


def measure(figure, df, device):
    if figure == 15:
        return accuracy(df, device)
    if figure == 12:
        return preprocessing(df, device)
    if figure == 13:
        variants = ablation(df)
        scores = device.selected(variants).GFLOPS.to_numpy().reshape(4, len(df)).T
        out = pd.DataFrame(scores / scores[:, :1], columns=variants.variant.unique())
        out.insert(0, "Matrix", df.matrix)
        return out
    perf = device.selected(df)
    out = pd.DataFrame({"Matrix": df.matrix})
    if figure in (6, 7):
        out["CR"] = perf.products / perf.nnz_C
    if figure == 6:
        out[["n(A)", "nnz(A)"]] = df[["n(A)", "nnz(A)"]]
        out["Tile Shape"] = df.config.str.split("@").str[0].str.replace("x", "×")
        out["τ"] = df.config.map(lambda c: str(Fraction(config(c)[2], 8)))
        return out[["Matrix", "n(A)", "nnz(A)", "CR", "Tile Shape", "τ"]].sort_values(
            "CR", ascending=False
        )
    if figure == 9:
        out = pd.DataFrame({"A": df.matrix, "B": df.kind})
    if device.args.baselines:
        times = device.compare(df.join(perf), BASELINES)
        out[BASELINES] = times.rdiv(2e-6 * perf.products, axis=0)
    out["FlexSpGEMM"] = perf.GFLOPS
    return out.fillna(0) if figure == 8 else out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--figure", nargs="+", type=int, choices=FIGURES)
    group.add_argument("--all", action="store_true")
    parser.add_argument("--names", nargs="+", choices=list(catalog()), metavar="MATRIX")
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--jobs", type=int, default=4, help="Parallel make jobs")
    parser.add_argument(
        "--passes",
        type=int,
        help="Passes per configuration and baseline (Figure 9: 7, others: 3)",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    groups = {i: tasks(i, args.names) for i in (FIGURES if args.all else args.figure)}
    groups = {i: items for i, items in groups.items() if items}
    model = load_model()
    build(args.baselines, args.jobs)
    device = DeviceStudy(args)
    args.output.mkdir(parents=True, exist_ok=True)
    profiles = {}
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler())
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    for figure, pairs in groups.items():
        folder = args.output / f"figure_{figure}"
        dest = folder / f"figure_{figure}.csv"
        summary = folder / "run.log"
        device.folder = folder / "raw_logs"
        if summary.exists():
            stamp = datetime.fromtimestamp(summary.stat().st_mtime, timezone.utc)
            previous = (
                args.output
                / "archive"
                / stamp.strftime("%Y%m%dT%H%M%S.%fZ")
                / folder.name
            )
            previous.mkdir(parents=True)
            for path in (dest, summary, device.folder):
                if path.exists():
                    path.rename(previous / path.name)
        device.folder.mkdir(parents=True, exist_ok=True)
        device.passes = (
            args.passes if args.passes is not None else (7 if figure == 9 else 3)
        )
        handler = logging.FileHandler(summary)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(handler)
        start = monotonic()
        log.info(
            "Figure %d, GPUs %s, %d passes, batch %s",
            figure,
            args.gpus,
            device.passes,
            batch,
        )
        rows = []
        for name, kind in pairs:
            pair = (name, kind)
            raw = device.archive(pair, "FlexSpGEMM", f"{name}_{kind}")
            if pair not in profiles:
                log.info("Feature Extraction %s %s", name, kind)
                a, b = operands(name, kind)
                profiles[pair] = profile(
                    model,
                    ROOT / a,
                    args.gpus[len(profiles) % len(args.gpus)],
                    None if a == b else ROOT / b,
                    runner=raw,
                )
                with raw.path.open("a") as f:
                    print(name, kind, profiles[pair]["config"], file=f)
                # Later measurements append to the same file.
                raw.profile_log = raw.path.read_bytes()
            info = profiles[pair]
            log.info("%s %s %s", name, kind, info["config"])
            if figure == 12:
                log.info(
                    "%s Feature Extraction %.6f ms, LightGBM Inference %.6f ms",
                    name,
                    info["Feature Extraction"],
                    info["LightGBM Inference"],
                )
            rows.append(dict(matrix=name, kind=kind, **info))
        out = measure(figure, pd.DataFrame(rows), device)
        out.to_csv(dest, index=False, float_format="%.2f")
        log.info(
            "Figure %d: %d rows in %s (%.3f s)",
            figure,
            len(out),
            dest,
            monotonic() - start,
        )
        log.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    main()
