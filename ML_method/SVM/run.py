"""Predict tile configurations using the A100 SVM checkpoint."""

import ctypes as ct
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from data.download import TEST
from ML_method.features import HARDWARE, feature_names, gpu_predict, run


def predict(samples, gpu=0, runner=subprocess.run):
    # scikit-learn 0.24.2 uses Python 3.9.
    return runner(
        [
            "conda",
            "run",
            "-n",
            "FlexSpGEMM-SVM",
            "--no-capture-output",
            "python",
            "-s",
            __file__,
            "--stdin",
            str(gpu),
        ],
        input=json.dumps(samples),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.splitlines()


def classify(samples, gpu):
    with (HERE / "svm_checkpoint.pkl").open("rb") as f:
        state = pickle.load(f)
    model, scaler = state["model"], state["scaler"]
    paths = (ct.c_char_p * len(samples))(
        *(os.fsencode(TEST / f"{name}.mtx") for name in samples)
    )
    names = feature_names() + list(HARDWARE)
    columns = np.array([names.index(k) for k in state["feature_cols"]], np.int32)
    classes = len(model.classes_)
    offsets = np.cumsum([0, *model.n_support_], dtype=np.int32)
    pairs = np.column_stack(np.triu_indices(classes, 1)).astype(np.int32)
    labels = gpu_predict(
        "svm",
        gpu,
        len(samples),
        (
            len(samples),
            len(model.support_vectors_),
            len(columns),
            classes,
            model._gamma,
            paths,
        ),
        (
            columns,
            np.array(list(HARDWARE.values()), np.float64),
            scaler.mean_,
            scaler.scale_,
            model.support_vectors_,
            model.dual_coef_,
            model.intercept_,
            model.classes_.astype(np.int32),
            offsets,
            pairs,
        ),
    )
    for label in labels:
        m, n, k = np.unravel_index(int(label), (3, 3, 9))
        print(f"{8 << m}x{8 << n}@{k}/8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--stdin"]:
        classify(json.load(sys.stdin), int(sys.argv[2]))
    else:
        run(predict)
