"""USGS catalogue -> monthly number of earthquakes in 9 regions around Japan."""

from pathlib import Path

import numpy as np
import pandas as pd

CATALOGUE = Path(__file__).parent.parent / "data" / "usgs_japan_1973_2022.csv"
LAT_EDGES = np.linspace(30, 46, 4)
LON_EDGES = np.linspace(128, 148, 4)
WINDOW = 24  # months of history given to every model


def monthly_counts(path=CATALOGUE) -> pd.DataFrame:
    """One row per month, one column per region (3 x 3 grid), magnitude 4.5 and above."""
    quakes = pd.read_csv(path, parse_dates=["time"])
    row = np.clip(np.digitize(quakes.latitude, LAT_EDGES) - 1, 0, 2)
    col = np.clip(np.digitize(quakes.longitude, LON_EDGES) - 1, 0, 2)
    month = quakes.time.dt.tz_localize(None).dt.to_period("M")
    counts = quakes.groupby([month, row * 3 + col]).size().unstack(fill_value=0)
    every_month = pd.period_range(month.min(), month.max(), freq="M")
    return counts.reindex(index=every_month, columns=range(9), fill_value=0)


def make_windows(series: np.ndarray, window=WINDOW):
    """series (months, regions) -> X (samples, window), y (samples,), month index of each y."""
    X, y, when = [], [], []
    for t in range(window, len(series)):
        X.append(series[t - window:t].T)
        y.append(series[t])
        when.append(np.full(series.shape[1], t))
    return np.concatenate(X), np.concatenate(y), np.concatenate(when)


def time_split(when, n_months, train=0.70, val=0.15):
    """Past / recent past / future. A random split would leak the future into training."""
    a, b = int(n_months * train), int(n_months * (train + val))
    return when < a, (when >= a) & (when < b), when >= b
