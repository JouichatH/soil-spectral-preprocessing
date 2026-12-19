# Selecting preprocessing for a titration model

[Geoderma paper](https://doi.org/10.1016/j.geoderma.2025.117645) · [Transformations](preprocessing.py) · [Grouped search](search.py) · [Two input sets](study.py)

## What the signal means

Each row is one soil. A band describes how strongly that soil absorbs infrared light at a particular wavenumber. Grinding, moisture and packing can change baselines and scatter light. The purpose of the comparison is to see which spectral information helps predict pH gain at an unseen soil’s dose. A cleaner-looking curve need not yield a smaller error.

The study averaged four scans per soil and interpolated within 650–3,950 cm⁻¹ at 1.5 cm⁻¹ intervals. `study_grid` expects averaged absorbance and produces 2,201 columns. The public input files contain 100 measured spectra at 2 cm⁻¹. Interpolation changes the sampling grid without adding instrumental information.

| Recipe | Operation | What changes |
| --- | --- | --- |
| Raw | Retain the aligned spectrum | Baseline for comparison |
| SG0, SG1, SG2 | Fit a local quadratic and evaluate its level, slope or curvature | Smoothing or derivative contrast |
| SNV | Subtract the scan mean and divide by its population standard deviation | Constant offset and multiplicative scale |
| SG0-SNV | Smooth before row standardization | Contribution of high-frequency variation to the scale |
| SNV-DT | Project each standardized scan onto 1, wavenumber and its square, then subtract that fit | Residual baseline curvature |
| SG0-SNV-DT | Smooth, standardize and detrend in that order | Both noise and baseline |
| SG1-SNV | Standardize the derivative | Relative slopes |

The example uses 11 points, degree two, mirror boundaries and derivatives per cm⁻¹. A fixed window covers a different interval when grid spacing changes. The [animated guide](GUIDE.md) also shows two extensions. MSC estimates a training-only reference mean, regresses each spectrum on that reference and corrects the intercept and slope. Continuum removal divides positive VisNIR reflectance by its upper envelope. It is outside the MIR search.

## Comparing candidates

One row in the response table represents a cumulative dose. Its label is treated pH minus initial pH. Spectral inputs include dose. Hybrid inputs add initial pH. The target still uses initial pH in both cases. Only spectral columns enter the transformations.

1. Assign all doses for a soil to the same partition. Reserve 20% of soils. In each of five development folds, apply the same held-out soil IDs to every candidate.
2. Fit PLS regression with 2, 5 or 10 latent components or Cubist with five committees. PLS learns directions related to the response. Cubist averages committees of rule-based linear models. Both fit only on the current training fold.
3. For each soil, average squared pH errors over its readings. Take the square root of the mean across soils. This gives equal weight to curves of different lengths. Fit each selected model on the full development set before predicting the reserved soils.
4. For the secondary tenfold assessment reuse the selection and refit on nine folds at a time. The mean fold RMSE and pooled RMSE can differ. The secondary assessment reuses development soils and is not an independent confirmation.

`search.py` compares ten transformations including MSC on the hybrid inputs. `study.py` compares the nine paper choices separately for spectral and hybrid inputs. It returns both development rankings and the two assessments. Both command-line examples keep every tenth channel after filtering to shorten runtime. Pass `step=1` to `assess` for all channels.

For a larger search call `assess(study_grid(scans), readings, trials=100)`. This replaces the four fixed settings with two Optuna studies per treatment and input set. Tune PLS components (2–50 within the available dimensions) or Cubist committees (1–20) and neighbors (0–9). All candidates reuse the development folds. This can require 18,000 inner fits. The search ranges and random seed are explicit public settings. Use a small trial count to test the interface first.

The [titration repository](https://github.com/JouichatH/soil-titration) covers Bayesian tuning, chemical baselines and interpretation. The paper tuned model parameters, whereas the default example holds a small set of learner configurations fixed to isolate preprocessing. The selected demonstration recipe describes simulated pH responses. Only the paper's original table reports performance on the 418 study soils.
