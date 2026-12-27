"""Select the tile shape and density threshold with the released C_62 ranker."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ML_method.features import HARDWARE, INFERENCE, gpu_predict

BIN = ROOT / "bin"
FLEX = BIN / "flexspgemm"


SHAPES = [(m, n) for m in (8, 16, 32) for n in (8, 16, 32)]
CONFIGS = [f"{m}x{n}@{k}/8" for m, n in SHAPES for k in range(9)]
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
    """Flatten the released numerical trees once, keeping thresholds in FP64."""
    model = lgb.Booster(model_file=str(Path(__file__).with_name("model.txt")))
    nodes, values = [], []

    def visit(tree):
        index = len(nodes)
        if "leaf_value" in tree:
            nodes.append((-1, 0, 0))
            values.append(tree["leaf_value"])
        else:
            nodes.append(None)
            values.append(tree["threshold"])
            left = visit(tree["left_child"])
            right = visit(tree["right_child"])
            nodes[index] = (tree["split_feature"], left, right)
        return index

    roots = [visit(t["tree_structure"]) for t in model.dump_model()["tree_info"]]
    return (
        np.array(roots, np.int32),
        np.array(nodes, np.int32),
        np.array(values, np.float64),
    )


def build(baselines=False, jobs=4):
    targets = [FLEX, INFERENCE]
    if baselines:
        targets.extend([BIN / "TileSpGEMM", BIN / "spECK"])
    subprocess.run(
        ["make", "-s", f"-j{jobs}", *(p.relative_to(ROOT) for p in targets)],
        cwd=ROOT,
        check=True,
        stdout=sys.stderr,
    )


def profile(model, path, gpu, right=None, log_path=None, passes=0):
    roots, nodes, values = model
    info = np.empty(2, np.int32)
    extraction = np.empty(passes, np.float32)
    inference = np.empty(passes, np.float32)
    labels = gpu_predict(
        "lightgbm",
        gpu,
        1,
        (
            passes,
            inference.ctypes.data,
            len(roots),
            len(nodes),
            os.fsencode(path),
            os.fsencode(right) if right else None,
            info.ctypes.data,
            extraction.ctypes.data,
        ),
        (roots, nodes, values, np.array(HARDWARE_FEATURES, np.float64)),
    )
    config = CONFIGS[labels[0]]
    if log_path:
        with log_path.open("a") as f:
            print(f"GPU {gpu}", path, right or path, *info, config, file=f)
            for a, b in zip(extraction, inference):
                print("Feature Extraction", a, "LightGBM Inference", b, file=f)
    result = {"config": config, "n(A)": int(info[0]), "nnz(A)": int(info[1])}
    if passes:
        result["Feature Extraction"] = float(np.median(extraction))
        result["LightGBM Inference"] = float(np.median(inference))
    return result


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
