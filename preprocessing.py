"""One row per soil. MIR absorbance is sampled on increasing wavenumbers."""

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

# The nine panels of Figure 3, including the untreated comparison.
PAPER = ("Raw", "SG0", "SG1", "SG2", "SNV", "SG0-SNV", "SNV-DT", "SG0-SNV-DT", "SG1-SNV")
RECIPES = (*PAPER, "MSC")


def align(x, scans, grid):
    """Align instrument scans before averaging replicates. Never extrapolate."""
    x, y, grid = [np.asarray(a, dtype=float) for a in (x, scans, grid)]
    if x.ndim != 1 or x.size < 2 or y.ndim != 2 or y.shape[1] != len(x):
        raise ValueError("Expected one coordinate per spectral column.")
    if not all(np.isfinite(a).all() for a in (x, y, grid)):
        raise ValueError("Spectra and coordinates must be finite.")
    if grid.ndim != 1 or grid.size < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError("The output grid must be increasing.")
    if np.all(np.diff(x) < 0):
        x, y = x[::-1], y[:, ::-1]
    if not np.all(np.diff(x) > 0):
        raise ValueError("Duplicate or unordered instrument coordinates.")
    return interp1d(x, y, assume_sorted=True, bounds_error=True)(grid)


def snv(y):
    """Standard normal variate with the population SD used in my original code."""
    sd = y.std(axis=1, keepdims=True)
    if np.any(sd <= 1e-12):
        raise ValueError("A flat scan cannot be standardized.")
    return (y - y.mean(axis=1, keepdims=True)) / sd


def trend(grid, y):
    """Fit a separate quadratic baseline to each row."""
    t = (grid - grid.mean()) / grid.std()
    design = np.column_stack([np.ones_like(t), t, t**2])
    coefficients = np.linalg.lstsq(design, y.T, rcond=None)[0]
    return (design @ coefficients).T


def msc(y, reference):
    """Regress each scan on the training mean and undo its offset and slope."""
    ref = np.asarray(reference, dtype=float)
    if ref.shape != (y.shape[1],) or not np.isfinite(ref).all() or ref.std() <= 1e-12:
        raise ValueError("Provide a non-flat training reference on the same grid.")
    centered = ref - ref.mean()
    slope = (y @ centered / (centered @ centered))[:, None]
    if np.any(slope <= 1e-12):
        raise ValueError("MSC needs a positive slope. Check the scan and reference.")
    return (y - y.mean(axis=1, keepdims=True)) / slope + ref.mean()


def transform(scans, grid, recipe, *, reference=None, window=11):
    """Apply a named MIR recipe from left to right. No dose or pH columns here."""
    y = np.asarray(scans, dtype=float)
    x = np.asarray(grid, dtype=float)
    if recipe not in RECIPES:
        raise ValueError(f"Unknown recipe {recipe!r}. Choose from {RECIPES}.")
    if x.ndim != 1 or x.size < 3 or y.ndim != 2 or y.shape[1] != len(x):
        raise ValueError("Expected a matrix with one column per wavenumber.")
    if not np.isfinite(y).all() or not np.isfinite(x).all() or not np.all(np.diff(x) > 0):
        raise ValueError("Use finite scans on an increasing grid.")
    if np.any(np.ptp(y, axis=1) <= 1e-12):
        raise ValueError("Check for a flat scan.")
    for step in recipe.split("-"):
        if step in ("SG0", "SG1", "SG2"):
            delta = x[1] - x[0]
            if not np.allclose(np.diff(x), delta):
                raise ValueError("Resample onto an equally spaced grid before filtering.")
            if window % 2 != 1 or not 3 <= window <= len(x):
                raise ValueError("Use an odd window between 3 and the number of channels.")
            y = savgol_filter(y, window, 2, deriv=int(step[-1]), delta=delta, mode="mirror")
        elif step == "SNV":
            y = snv(y)
        elif step == "DT":
            y = y - trend(x, y)
        elif step == "MSC":
            y = msc(y, reference)
        elif step != "Raw":
            raise ValueError(f"Unknown processing step {step!r}.")
    return y


def continuum(wavelength, reflectance):
    """Upper straight-line envelope of one positive reflectance spectrum."""
    x, r = np.asarray(wavelength, float), np.asarray(reflectance, float)
    if x.ndim != 1 or x.size < 2 or x.shape != r.shape or not np.all(np.diff(x) > 0):
        raise ValueError("Use increasing wavelengths and one reflectance per wavelength.")
    if not np.isfinite(x).all() or not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("Use finite wavelengths and positive reflectance.")
    hull = []
    for i in range(len(x)):
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (r[b] - r[a]) / (x[b] - x[a]) > (r[i] - r[b]) / (x[i] - x[b]):
                break
            hull.pop()
        hull.append(i)
    return np.interp(x, x[hull], r[hull])
