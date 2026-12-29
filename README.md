# Laplace Approximation and Predictive Uncertainty

An independent, exploratory research pilot using public data. Results are specific to the setup below and are not general conclusions.

## Research question

How do a point estimate, local Laplace approximation and subject-bootstrap ensemble compare?

## Method

Distinguish sitting from standing in UCI HAR. Fit standardization and PCA with 16 components on the training subjects, then fit regularized logistic regression including a penalized intercept. Compare its point estimate to 300 Gaussian Laplace parameter draws and an eight-model ensemble bootstrapped over training subjects. The binary train and test splits contain 1,998 and 1,023 windows.

**Public data:** [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Consult the original licenses before reuse.

## Results

Test accuracy is **85.83%** for the point estimate, **85.92%** for Laplace and **86.12%** for the subject-bootstrap ensemble. The figure compares calibration curves and error across five predictive-standard-deviation bins.

![Study results](results/17-laplace-uncertainty/figure.png)

[Full numerical results](results/17-laplace-uncertainty/summary.json)

## Limitations

The Gaussian approximation is local and model-dependent; it is not an exact decomposition of epistemic uncertainty. Test windows from the same participant are dependent. Bootstrapping training subjects does not supply a test confidence interval.

## Reproduce

Use Python 3.12 and a CPU environment. Data files and model weights are not included. The downloader validates SHA-256 checksums; if an upstream file changes, it fails rather than silently accepting different data.

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
```

Re-run into a new output directory; existing results are never overwritten:

```bash
python study.py --output reproductions
```

Default seed: 2026; 3 CPU threads. The JSON file records the measured conditions. Minor numerical differences across hardware or dependency versions are possible.

## Reference

[Daxberger et al., Laplace Redux: Effortless Bayesian Deep Learning](https://arxiv.org/abs/2106.14806), 2021.
