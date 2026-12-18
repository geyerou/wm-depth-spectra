"""Three-gamma responses and expected spectral estimates for Supplementary Fig. S13."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.fft import rfft
from scipy.signal.windows import dpss, hann

import spectra

REGIONS = ("Inner", "Middle", "Outer")
DT = 0.08
TIME = np.arange(500) * DT
PERIOD = 1440  # seconds, common Fourier grid for both repetition times
FREQ = spectra.fm * 1000  # mHz
BAND = FREQ >= 10
TARGET = np.flatnonzero((FREQ >= 45) & (FREQ <= 75 + 1e-8))
RETAIN = BAND.copy()
RETAIN[TARGET[0] - 2 : TARGET[-1] + 3] = False


def gamma(mode, sd):
    """Gamma density scaled to one at its mode, with time in seconds."""
    scale = (np.sqrt(mode**2 + 4 * sd**2) - mode) / 2
    x = np.maximum(TIME, 1e-99) / mode
    return np.exp(mode / scale * (np.log(x) + 1 - x))


def parameters(region, sd, variant):
    peak = (10.0, 9.75, 6.5)[region]
    dip = (0.5, 0.3, 0.1)[region]
    if variant == "common":
        peak, dip = 7.9, 0.31 / 0.72
    elif variant == "no_dip":
        dip = 0
    elif variant == "deeper":
        dip *= 1.5
    return peak, dip, sd


def response(peak, dip, sd):
    return gamma(peak, sd) - dip * gamma(2.9, 1.0) - gamma(18, 4) / 12


def gain(h):
    return DT**2 * abs(rfft(h, n=round(PERIOD / DT))) ** 2


def curves(out, sd=1.95, variant="regional", tau=111):
    """Panels a–c use the common selection across the nine held-out groups."""
    f = np.linspace(0, 100, 301)
    pd.DataFrame({"mHz": f, "A": 1.0, "B": np.exp(-tau * f / 1000)}).to_csv(
        out / "inputs.csv", index=False
    )
    h = {name: response(*parameters(j, sd, variant)) for j, name in enumerate(REGIONS)}
    pd.DataFrame({"seconds": TIME, **h}).to_csv(out / "hrfs.csv", index=False)
    freq = np.arange(289) / PERIOD
    g = {name: gain(y)[: len(freq)] for name, y in h.items()}
    pd.DataFrame({"mHz": freq * 1000, **g}).to_csv(out / "gain.csv", index=False)


def kernel(tr, taper, frequencies):
    """Fold the detrended periodogram weights onto positive frequencies."""
    t = np.arange(len(taper))
    x = np.linspace(-1, 1, len(t))
    a = np.exp(-2j * np.pi * frequencies[:, None] * t * tr) * taper
    a -= a.mean(1, keepdims=True)
    a -= (a @ x / (x @ x))[:, None] * x
    z = abs(np.fft.fft(a, n=round(PERIOD / tr))) ** 2
    j = np.arange(z.shape[1] // 2 + 1)
    folded = z[:, j] + z[:, -j]
    folded[:, [0, -1]] *= 0.5
    return folded / (z.shape[1] * (taper @ taper))


@lru_cache(None)
def windows(tr):
    n = round(360 / tr)
    tapers = dpss(n, 2, Kmax=3, sym=False)
    mt = sum(kernel(tr, t, spectra.fm) for t in tapers) / 3
    low = spectra.fw[(spectra.fw >= 0.01) & (spectra.fw <= 0.08)]
    welch = kernel(tr, hann(n // 2, sym=False), low).sum(0) / 180
    return np.vstack([welch, mt])


@lru_cache(None)
def basis(tr, params, tau):
    """Rows N, A and B. Column 0 integrates Welch power, the rest give multitaper PSD."""
    w = windows(tr)
    f = np.arange(w.shape[1]) / PERIOD
    g = gain(response(*params))[: len(f)]
    return np.stack([np.ones_like(f), g, g * np.exp(-tau * f)]) @ w.T


def residual(psd):
    log_power = np.log(psd[..., spectra.sel]) @ spectra.L.T
    return log_power - (log_power @ spectra.coef.T) @ spectra.B.T


def measures(prediction):
    psd = prediction[..., 1:]
    p = psd[..., BAND]
    cumulative = np.cumsum(p, axis=-1)
    half = cumulative[..., -1:] / 2
    k = (cumulative < half).sum(-1, keepdims=True)
    fraction = (half - np.take_along_axis(cumulative, k, -1)) / np.take_along_axis(p, k, -1)
    median = FREQ[BAND][k] + (0.5 + fraction) * 1000 / 360
    r60 = residual(psd)[..., spectra.band].mean(-1)
    return np.stack([prediction[..., 0], median[..., 0], r60], axis=-1)
