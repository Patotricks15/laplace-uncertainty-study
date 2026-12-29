"""Laplace Approximation and Predictive Uncertainty: reproducible research pilot."""
from __future__ import annotations
import argparse
import io
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from common import RESULTS, SEED, binary_metrics, checked_path, har, save_result


def laplace_draws(x: np.ndarray, y: np.ndarray, draws: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    classifier = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(x, y)
    theta = classifier.coef_[0]
    p = expit(x @ theta)
    hessian = x.T @ ((p * (1 - p))[:, None] * x) + np.eye(x.shape[1])
    covariance = np.linalg.inv(hessian)
    rng = np.random.default_rng(seed)
    samples = rng.multivariate_normal(theta, covariance, size=draws, check_valid="raise")
    return theta, samples


def reliability_points(y: np.ndarray, p: np.ndarray) -> list[dict]:
    bins = np.minimum((p * 10).astype(int), 9)
    return [{"n": int(mask.sum()), "predicted": float(p[mask].mean()), "observed": float(y[mask].mean())}
            for i in range(10) if (mask := bins == i).any()]


def run_laplace(x_train: np.ndarray, y_train: np.ndarray, groups_train: np.ndarray,
                x_test: np.ndarray, y_test: np.ndarray, output: Path, subjects: dict) -> None:
    train_mask = np.isin(y_train, [3, 4])
    test_mask = np.isin(y_test, [3, 4])
    y = (y_train[train_mask] == 4).astype(int)
    yt = (y_test[test_mask] == 4).astype(int)
    x = x_train[train_mask]
    xt = x_test[test_mask]
    groups = groups_train[train_mask]
    pca = PCA(n_components=16, random_state=SEED).fit(x)
    x = np.column_stack((np.ones(len(x)), pca.transform(x)))
    xt = np.column_stack((np.ones(len(xt)), pca.transform(xt)))
    theta, samples = laplace_draws(x, y, 300, SEED)
    map_p = expit(xt @ theta)
    draws = expit(xt @ samples.T)
    laplace_p = draws.mean(axis=1)
    rng = np.random.default_rng(SEED)
    unique = np.unique(groups)
    ensemble = []
    for _ in range(8):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
        classifier = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(x[indices], y[indices])
        ensemble.append(classifier.predict_proba(xt)[:, 1])
    ensemble_p = np.mean(ensemble, axis=0)
    result = {"dataset": "UCI HAR: sitting versus standing", "seed": SEED, "subjects": subjects,
              "n_train": len(y), "n_test": len(yt), "pca_components": 16,
              "laplace_draws": 300, "bootstrap_ensemble_models": 8,
              "methods": {name: binary_metrics(yt, p) for name, p in
                          (("map", map_p), ("laplace", laplace_p), ("subject_bootstrap_ensemble", ensemble_p))},
              "reliability": {name: reliability_points(yt, p) for name, p in
                              (("map", map_p), ("laplace", laplace_p), ("subject_bootstrap_ensemble", ensemble_p))},
              "notes": "Gaussian approximation to ridge-logistic posterior; ensemble resamples training subjects; no claim of exact epistemic uncertainty."}
    uncertainty = draws.std(axis=1)
    bins = np.array_split(np.argsort(uncertainty), 5)
    result["uncertainty_bins"] = [{"n": len(ind), "mean_sd": float(uncertainty[ind].mean()),
                                   "error_rate": float(np.mean((laplace_p[ind] >= 0.5) != yt[ind]))}
                                  for ind in bins]
    folder = save_result("17-laplace-uncertainty", result, output)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot([0, 1], [0, 1], "--", color="#777")
    for name, points in result["reliability"].items():
        axes[0].plot([r["predicted"] for r in points], [r["observed"] for r in points],
                     marker="o", label=name)
    axes[0].set(xlabel="Mean predicted probability", ylabel="Observed fraction",
                title="Binary reliability; 10 bins", xlim=(0, 1), ylim=(0, 1))
    axes[0].legend(fontsize=8)
    axes[1].plot([r["mean_sd"] for r in result["uncertainty_bins"]],
                 [r["error_rate"] for r in result["uncertainty_bins"]], marker="o")
    axes[1].set(xlabel="Mean posterior predictive standard deviation",
                ylabel="Error rate", title="Five equal-size uncertainty bins", ylim=(0, 1))
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(folder / "figure.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Laplace Approximation and Predictive Uncertainty")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads and epochs must be positive")
    folder = args.output / "17-laplace-uncertainty"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {folder}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):

        x, y, groups, x_test, y_test, test_groups = har()
        train_idx, val_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(x, y, groups))
        scaler = StandardScaler().fit(x[train_idx])
        x_train = scaler.transform(x[train_idx]).astype(np.float32)
        x_val = scaler.transform(x[val_idx]).astype(np.float32)
        x_test = scaler.transform(x_test).astype(np.float32)
        subjects = {"train": len(np.unique(groups[train_idx])), "validation": len(np.unique(groups[val_idx])),
                    "test": len(np.unique(test_groups))}
        if (set(groups[train_idx]) & set(groups[val_idx])
                or set(groups[train_idx]) & set(test_groups)
                or set(groups[val_idx]) & set(test_groups)):
            raise ValueError("Subject overlap between train, validation or test")

        run_laplace(x_train, y[train_idx], groups[train_idx], x_test, y_test, args.output, subjects)


if __name__ == "__main__":
    main()
