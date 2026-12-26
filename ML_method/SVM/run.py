"""Predict tile configurations using the published SVM checkpoint."""

import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def constant_kernel(x, y):
    # The checkpoint references __main__.constant_kernel.
    return np.full((len(x), len(y)), 0.5)


def predict(samples, runner=subprocess.run):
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
        ],
        input=json.dumps(samples),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.splitlines()


def classify(samples):
    with (HERE / "svm_checkpoint.pkl").open("rb") as f:
        state = pickle.load(f)
    x = np.array(
        [[row[k] for k in state["feature_cols"]] for row in samples], dtype=np.float64
    )
    labels = state["model"].predict(state["scaler"].transform(x))
    for label in labels:
        m, n, k = np.unravel_index(int(label), (3, 3, 9))
        print(f"{8 << m}x{8 << n}@{k}/8")


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdin"]:
        classify(json.load(sys.stdin))
    else:
        sys.path.insert(0, str(HERE.parents[1]))
        from ML_method.features import run

        run(predict)
