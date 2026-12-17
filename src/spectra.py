"""Welch and multitaper spectra in %BOLD squared per Hz, excluding DC, through 0.20 Hz."""

import numpy as np
from scipy.fft import rfft
from scipy.signal.windows import dpss, hann


def logfit(freq, band):
    # log-frequency trapezoidal quadrature, linear interpolation of ln PSD.
    t = np.linspace(np.log(1 / 30), np.log(0.2), 128)
    X = np.log(freq[band])
    L = np.stack([np.interp(t, X, col) for col in np.eye(len(X))], 1)
    w = np.ones(len(t))
    w[[0, -1]] = 0.5
    w /= w.sum()
    x = t - t @ w
    B = np.stack([np.ones(len(x)), -x], 1)
    hold = (np.exp(t) >= 0.045) & (np.exp(t) <= 0.075)

    def coeff(a):
        Z = B.T * a
        return np.linalg.solve(Z @ B, Z)

    return B, L, hold, coeff(w)


names = ["welch_power", "perAF", "mu", "f50", "beta", "fraction", "resid60"]
fm = np.arange(1, 73) / 360
fw = np.arange(1, 37) / 180
sel = fm >= 1 / 30
B, L, band, coef = logfit(fm, sel)


def detrend(x):
    z = np.linspace(-1, 1, x.shape[1])
    return x - x.mean(1)[:, None] - ((x @ z) / (z @ z))[:, None] * z


def compute(v, tr):
    n, nt = v.shape
    assert nt * tr == 360
    nw = nt // 2
    tap = dpss(nt, 2, Kmax=3, sym=False)
    h = hann(nw, sym=False)
    M = np.empty((n, 7))
    P = np.empty((n, 72), "f4")
    W = np.empty((n, 36), "f4")
    for start in range(0, n, 1800):
        a = slice(start, start + 1800)
        x = v[a].astype(float)
        u = x.mean(1)[:, None]
        x = (x - u) * (100 / u)
        dx = detrend(x)
        p = sum(np.abs(rfft(dx * t, axis=1)[:, 1:73]) ** 2 * (2 * tr / (t @ t)) for t in tap) / 3
        w = (
            sum(
                np.abs(rfft(detrend(x[:, i : i + nw]) * h, axis=1)[:, 1:37]) ** 2
                for i in [0, nw // 2, nw]
            )
            * (2 * tr / (h @ h))
            / 3
        )
        y = np.log(np.maximum(p[:, sel], 1e-25)) @ L.T
        ab = y @ coef.T
        r = (y - ab @ B.T)[:, band].mean(1)
        spec = p[:, fm >= 0.01]
        scale = spec.sum(1)
        normalized = spec / scale[:, None]
        cdf = np.cumsum(normalized, axis=1)
        ix = (cdf < 0.5).sum(1)
        j = np.arange(len(ix))
        median = fm[fm >= 0.01][ix] + (0.5 - (cdf[j, ix] - 0.5) / normalized[j, ix]) * fm[0]
        frac = p[:, (fm >= 0.01) & (fm <= 0.08)].sum(1) * fm[0] / (scale * fm[0])
        M[a] = np.column_stack(
            [
                w[:, (fw >= 0.01) & (fw <= 0.08)].sum(1) * fw[0],
                abs(x).mean(1),
                ab[:, 0],
                median,
                ab[:, 1],
                frac,
                r,
            ]
        )
        P[a] = p
        W[a] = w
    assert np.isfinite(M).all() and np.isfinite(P).all() and np.isfinite(W).all()
    assert (M[:, :2] >= 0).all() and (M[:, 5] >= 0).all() and (M[:, 5] <= 1).all()
    return M, P, W
