"""Repeated subject-split study; the original pilot remains in study.py."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import HASHES, binary_metrics, har
from study import laplace_draws, reliability_points

SEEDS = (2026, 2027, 2028, 2029, 2030)
METHODS = ("map", "laplace", "subject_bootstrap")


def binary_subset(x, y, groups):
    mask = np.isin(y, [3, 4])
    return x[mask], (y[mask] == 4).astype(int), groups[mask]


def split_subjects(y, groups, seed):
    train, validation = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                             .split(np.zeros(len(y)), y, groups))
    if set(groups[train]) & set(groups[validation]):
        raise ValueError("Training and validation subjects overlap")
    return train, validation


def subject_bootstrap_interval(y, p_a, p_b, groups, seed, repetitions=2000):
    """Percentile interval for window-weighted paired NLL difference a minus b."""
    subjects, inverse = np.unique(groups, return_inverse=True)
    if len(subjects) < 2 or repetitions < 1:
        raise ValueError("Need at least two subjects and one resample")
    eps = np.finfo(float).eps
    a = np.clip(p_a, eps, 1 - eps)
    b = np.clip(p_b, eps, 1 - eps)
    difference = -(y * np.log(a) + (1 - y) * np.log1p(-a))
    difference += y * np.log(b) + (1 - y) * np.log1p(-b)
    sums = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(subjects), size=(repetitions, len(subjects)))
    values = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return {"estimate": float(difference.mean()),
            "lower": float(np.quantile(values, .025)),
            "upper": float(np.quantile(values, .975)),
            "repetitions": repetitions}


def risk_coverage(y, probabilities, uncertainty):
    order = np.argsort(uncertainty, kind="stable")
    errors = ((probabilities >= .5) != y)[order]
    points = []
    for coverage in np.linspace(.1, 1, 10):
        n = max(1, int(round(coverage * len(y))))
        points.append({"coverage": n / len(y), "risk": float(errors[:n].mean())})
    return points


def run_seed(x, y, groups, xt, yt, test_groups, seed, draws, models):
    train, validation = split_subjects(y, groups, seed)
    scaler = StandardScaler().fit(x[train])
    train_x = scaler.transform(x[train])
    validation_x = scaler.transform(x[validation])
    test_x = scaler.transform(xt)
    pca = PCA(n_components=16, svd_solver="full").fit(train_x)
    design = lambda values: np.column_stack((np.ones(len(values)), pca.transform(values)))
    train_x, validation_x, test_x = map(design, (train_x, validation_x, test_x))
    theta, samples = laplace_draws(train_x, y[train], draws, seed)
    rng = np.random.default_rng(seed + 10000)
    subject_ids = np.unique(groups[train])
    ensemble = []
    for _ in range(models):
        selected = rng.choice(subject_ids, size=len(subject_ids), replace=True)
        indices = np.concatenate([np.flatnonzero(groups[train] == s) for s in selected])
        classifier = LogisticRegression(C=1., fit_intercept=False, max_iter=2000)
        classifier.fit(train_x[indices], y[train][indices])
        ensemble.append(classifier.coef_[0])
    coefficients = np.asarray(ensemble)

    def predictions(z):
        posterior = expit(z @ samples.T)
        return ({"map": expit(z @ theta), "laplace": posterior.mean(axis=1),
                 "subject_bootstrap": expit(z @ coefficients.T).mean(axis=1)},
                posterior.std(axis=1))

    val_p, _ = predictions(validation_x)
    test_p, sd = predictions(test_x)
    result = {
        "seed": seed,
        "subjects": {"train": subject_ids.tolist(),
                     "validation": np.unique(groups[validation]).tolist(),
                     "test": np.unique(test_groups).tolist()},
        "n": {"train": len(train), "validation": len(validation), "test": len(yt)},
        "validation": {name: binary_metrics(y[validation], p) for name, p in val_p.items()},
        "test": {name: binary_metrics(yt, p) for name, p in test_p.items()},
        "test_by_subject": {
            str(subject): {name: binary_metrics(yt[test_groups == subject], p[test_groups == subject])
                           for name, p in test_p.items()}
            for subject in np.unique(test_groups)
        },
    }
    return result, test_p, sd


def plot_results(runs, detail, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    colors = ("#4c78a8", "#f58518", "#54a24b")
    for name, color in zip(METHODS, colors):
        axes[0, 0].plot([r["seed"] for r in runs], [r["test"][name]["nll"] for r in runs],
                        marker="o", label=name, color=color)
        pts = detail["reliability"][name]
        axes[0, 1].plot([p["predicted"] for p in pts], [p["observed"] for p in pts],
                        marker="o", label=name, color=color)
    axes[0, 0].set(xlabel="Training-subject split seed", ylabel="Test NLL",
                   title="Sensitivity to training subjects")
    axes[0, 1].plot([0, 1], [0, 1], "--", color="gray")
    axes[0, 1].set(xlabel="Mean predicted probability", ylabel="Observed fraction",
                   title=f"Test reliability, seed {runs[0]['seed']}", xlim=(0, 1), ylim=(0, 1))
    for label, pts in detail["risk_coverage"].items():
        axes[1, 0].plot([p["coverage"] for p in pts], [p["risk"] for p in pts],
                        marker="o", label=label)
    axes[1, 0].set(xlabel="Fraction retained (least uncertain first)", ylabel="Error rate",
                   title="Selective prediction, Laplace mean")
    comparisons = detail["paired_test_nll_differences"]
    for row, (label, interval) in enumerate(comparisons.items()):
        axes[1, 1].plot([interval["lower"], interval["upper"]], [row, row], color=colors[row + 1])
        axes[1, 1].scatter(interval["estimate"], row, color=colors[row + 1], zorder=3)
    axes[1, 1].axvline(0, color="gray", linestyle="--")
    axes[1, 1].set(yticks=range(len(comparisons)), yticklabels=list(comparisons),
                   xlabel="Test NLL difference (method − MAP)",
                   title="95% subject bootstrap intervals, first seed")
    for ax in axes.flat:
        ax.grid(alpha=.2)
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "figure.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/expanded"))
    parser.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    with threadpool_limits(limits=args.threads):
        x, y, groups, xt, yt, test_groups = har()
        x, y, groups = binary_subset(x, y, groups)
        xt, yt, test_groups = binary_subset(xt, yt, test_groups)
        if set(groups) & set(test_groups):
            raise ValueError("Official train and test subjects overlap")
        runs = []
        prediction_archive = {"y": yt, "subjects": test_groups}
        detail = None
        for seed in SEEDS:
            print(f"Running seed {seed}", flush=True)
            run, predictions, sd = run_seed(x, y, groups, xt, yt, test_groups, seed, 1000, 16)
            runs.append(run)
            for name, probabilities in predictions.items():
                prediction_archive[f"{seed}_{name}"] = probabilities
            prediction_archive[f"{seed}_posterior_sd"] = sd
            if detail is None:
                p = predictions["laplace"]
                detail = {
                    "reliability": {name: reliability_points(yt, p) for name, p in predictions.items()},
                    "risk_coverage": {
                        "posterior probability SD": risk_coverage(yt, p, sd),
                        "1 − confidence": risk_coverage(yt, p, 1 - np.maximum(p, 1 - p)),
                    },
                    "paired_test_nll_differences": {
                        name + " − map": subject_bootstrap_interval(
                            yt, predictions[name], predictions["map"], test_groups, seed + 20000)
                        for name in ("laplace", "subject_bootstrap")
                    },
                }
        result = {
            "dataset": "UCI HAR, sitting (0) vs standing (1)",
            "data_sha256": HASHES["har.zip"],
            "setup": {"seeds": list(SEEDS), "validation_fraction_of_subjects": .2,
                      "pca_components": 16, "prior_precision": 1.0,
                      "posterior_draws": 1000, "bootstrap_models": 16, "threads": args.threads},
            "environment": {"python": sys.version, "platform": platform.platform(),
                            "numpy": np.__version__, "scipy": scipy.__version__,
                            "scikit_learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
            "runs": runs, "first_seed_detail": detail,
        }
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(args.output / "test_predictions.npz", **prediction_archive)
        plot_results(runs, detail, args.output)


if __name__ == "__main__":
    main()
