"""Benchmark the three methods on two real regression datasets, with and without distribution shift.

Run: python3 src/benchmark.py
Writes results/benchmark.csv and prints the table the README quotes.
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from conformal import Ridge, coverage, cv_plus, jackknife_plus, mean_width, split_conformal, winkler  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "results"
ALPHAS = [0.2, 0.1, 0.05]
REPEATS = 10
SUBSAMPLE = 2000  # keeps jackknife+ and CV+ affordable; stated in the README
METHODS = {"split": split_conformal, "jackknife+": jackknife_plus, "cv+": cv_plus}
DATASETS = {"ccpp": ("ccpp_clean.csv", "power_output"), "enb2012": ("enb2012_clean.csv", "heating_load")}


def load(name):
    file, target = DATASETS[name]
    df = pd.read_csv(DATA / file)
    if len(df) > SUBSAMPLE:
        df = df.sample(n=SUBSAMPLE, random_state=7).reset_index(drop=True)
    return df.drop(columns=[target]).values.astype(float), df[target].values.astype(float)


def run(name, X, y, alpha, shift=None, repeats=REPEATS):
    rows = []
    for r in range(repeats):
        rng = np.random.default_rng(r)
        idx = rng.permutation(len(X))
        if shift is None:
            cut = int(0.7 * len(X))
            tr, te = idx[:cut], idx[cut:]
        else:
            column, threshold = shift
            low = idx[X[idx, column] <= threshold]
            high = idx[X[idx, column] > threshold]
            tr, te = low[: int(0.8 * len(low))], high
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
        for method, fn in METHODS.items():
            lo, hi = fn(Ridge(1.0), Xtr, ytr, Xte, alpha=alpha)
            rows.append({"dataset": name, "alpha": alpha, "method": method, "repeat": r,
                         "coverage": coverage(yte, lo, hi), "width": mean_width(lo, hi),
                         "winkler": winkler(yte, lo, hi, alpha), "n_train": len(tr), "n_test": len(te)})
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for name in DATASETS:
        X, y = load(name)
        for alpha in ALPHAS:
            rows.extend(run(name, X, y, alpha))
    # shift case: train on cooler ambient temperature, test on the hottest third (CCPP only)
    X, y = load("ccpp")
    cut = np.quantile(X[:, 0], 2 / 3)
    for alpha in ALPHAS:
        rows.extend(run("ccpp_shift", X, y, alpha, shift=(0, cut), repeats=8))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "benchmark.csv", index=False)
    summary = (df.groupby(["dataset", "alpha", "method"])
                 .agg(coverage=("coverage", "mean"), coverage_sd=("coverage", "std"),
                      width=("width", "mean"), winkler=("winkler", "mean"), n_train=("n_train", "mean"))
                 .reset_index())
    summary["gap"] = summary["coverage"] - (1 - summary["alpha"])
    summary.round(4).to_csv(OUT / "summary.csv", index=False)

    for name in summary["dataset"].unique():
        print(f"\n== {name} ==")
        sub = summary[summary["dataset"] == name]
        print(sub.pivot(index="method", columns="alpha", values="coverage").round(3).to_string())
        print(sub.pivot(index="method", columns="alpha", values="width").round(2).to_string())
    (OUT / "summary.json").write_text(json.dumps(summary.round(4).to_dict("records"), indent=1), encoding="utf-8")
    print(f"\nwrote {OUT.relative_to(ROOT)}/benchmark.csv and summary.csv")


if __name__ == "__main__":
    main()
