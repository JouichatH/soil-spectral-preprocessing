"""Measured ICRAF–ISRIC spectra with simulated titration readings."""

from pathlib import Path

import numpy as np
import pandas as pd


def spectra(name="mir"):
    path = Path(__file__).parent / "samples" / f"{name}.csv"
    scans = pd.read_csv(path, index_col="soil_id")
    scans.columns = scans.columns.astype(int)
    return scans


def example(n=100, seed=17):
    scans = spectra().iloc[:n]
    rng = np.random.default_rng(seed)
    initial = rng.uniform(4.4, 5.8, len(scans))

    # An artificial link between two measured bands and the simulated response.
    # This is a teaching example, not a calibration for soil buffering capacity.
    contrast = (scans[3620] - scans[3700]).to_numpy()
    buffer = 1 / (1 + np.exp(-6 * (contrast - 0.3)))
    volume = np.arange(3, 31, 3)
    gain = (7.6 - initial[:, None]) * (1 - np.exp(-volume / (8 + 16 * buffer[:, None])))
    ph = initial[:, None] + gain + rng.normal(0, 0.04, gain.shape)
    readings = pd.DataFrame(
        {
            "soil_id": np.repeat(scans.index, len(volume)),
            "initial_ph": np.repeat(initial, len(volume)),
            "volume_ml": np.tile(volume, len(scans)),
            "ph": ph.ravel(),
        }
    )
    return scans, readings
