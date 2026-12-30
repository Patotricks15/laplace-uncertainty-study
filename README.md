# Laplace approximation and predictive uncertainty

This exploratory study compares a ridge-logistic point estimate, its local
Gaussian Laplace approximation, and a subject-bootstrap ensemble on sitting
versus standing in UCI Human Activity Recognition (HAR). It is not evidence
that any method is universally better or that its uncertainty is calibrated.

## Design

The official HAR train and test partitions have disjoint subjects. For each of
five prespecified seeds (2026–2030), split the official training subjects 80/20
into fitting and validation subjects. Restrict to sitting and standing first;
fit standardization and 16-component PCA **only** on fitting-subject windows.
Fit ridge logistic regression with C=1, including a penalized intercept. The
Laplace covariance is the inverse Hessian of the summed negative log likelihood
plus the identity prior precision; 1,000 parameter draws are averaged after the
sigmoid. The ensemble averages 16 logistic models fit to bootstrapped fitting
subjects, conditional on the same scaler and PCA. Validation is reported but
not used for tuning or selection. The official test subjects are unchanged
across seeds.

Accuracy, negative log likelihood (NLL), Brier score and ten-equal-width-bin ECE
are window-weighted. ECE depends on binning and is not a proper scoring rule.
Per-subject test scores and per-seed validation/test metrics are in the JSON.
The first seed additionally reports a paired, 2,000-replicate percentile
bootstrap of **test subjects** for NLL differences against MAP: entire subjects
are resampled, and windows receive equal weight within each replicate.
Intervals are descriptive and conditional on that fitted split.

The figure includes test NLL across fitting-subject splits; reliability curves
for the first split; error versus retained coverage when sorting Laplace
predictions by posterior probability standard deviation or by ordinary
classification confidence; and paired subject-bootstrap NLL intervals. The
posterior standard deviation is the spread of *conditional probabilities*
across parameter draws, not total predictive uncertainty.

## Expanded results

Across the five splits, test NLL ranged from 0.289–0.354 for MAP,
0.276–0.312 for Laplace, and 0.250–0.283 for the ensemble. The ensemble had
lower NLL than MAP in all five splits; test accuracy did not always improve.
For seed 2026, paired NLL differences versus MAP were −0.013
(95% subject-bootstrap interval −0.034 to 0.00009) for Laplace and −0.036
(−0.093 to −0.006) for the ensemble. These are exploratory comparisons on
the same nine test subjects, not independent confirmations.

The full results, subject identifiers, counts, metrics, and software
versions are in [the results JSON](results/expanded/summary.json). The
[prediction archive](results/expanded/test_predictions.npz) contains labels,
subject IDs, probabilities for each seed and method, and posterior standard
deviations so test metrics can be independently recalculated.

![Expanded study figure](results/expanded/figure.png)

## Limitations

The nine test participants are a small sample, and overlapping windows from
each participant are dependent. Subject bootstrap intervals do not account for
training-set, preprocessing, model-selection, or dataset uncertainty; repeated
splits share training and test subjects and are not independent replications.
The dataset and task are narrow; test data have been inspected for this
exploratory study and are not a fresh final confirmation set. The ensemble
does not refit preprocessing, while the Laplace approximation is local and
conditional on a Gaussian prior and fixed features. Neither is ground truth
epistemic uncertainty. No hyperparameter search, posterior predictive checks,
external validation, or causal claims are provided. The intervals and
reliability curves can be unstable with so few subjects.

## Reproduce

The expanded experiment ran locally with Python 3.12 and the versions recorded
in the output. Dependencies are listed in `requirements.txt`; the data archive
is not committed. Download it once with `python download_data.py` or provide
the identical archive at `data/har.zip`; loading verifies SHA-256. Consult the
[UCI HAR dataset page](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
for data provenance and license.

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
  python expanded_study.py --threads 3 --output reproductions/expanded
```

Run from the repository root. Nonempty output directories are rejected. The
fixed seeds control subject splits and Monte Carlo sampling, but floating-point
and library differences can change results slightly. Use an external compute
lock if running on a shared machine.

## Original pilot

The original [pilot code](study.py), [summary](results/17-laplace-uncertainty/summary.json)
and [figure](results/17-laplace-uncertainty/figure.png) are preserved. That
pilot used one split, 300 draws and eight bootstrap models, and fitted its scaler
before the binary restriction; PCA was fitted after restriction. Its results
are therefore not directly comparable to the expanded study.

## Reference

Daxberger et al., [Laplace Redux: Effortless Bayesian Deep Learning](https://arxiv.org/abs/2106.14806), 2021.
