"""Local nested log-spectrum models. One positive component per window."""

import numpy as np
from scipy.fft import irfft, rfft
from scipy.integrate import trapezoid
from scipy.signal.windows import dpss
from scipy.special import digamma

bias = digamma(3) - np.log(3)
fields = [
    "center",
    "fwhm_log",
    "log_gain",
    "relative",
    "background",
    "top",
    "height",
    "area",
    "score",
]


class Model:
    def __init__(self, label):
        self.label = label
        self.low = label == "low"
        lo, hi, mn, mx, widths = (
            (3, 15, 5, 11, [4, 6, 8]) if self.low else (12, 54, 17, 27, [4, 6, 8, 10])
        )
        self.s = slice(lo - 1, hi)
        self.j = np.arange(lo, hi + 1)
        self.mn = mn
        self.mx = mx
        self.c, self.w = np.array([(c, w) for c in range(mn - 1, mx + 2) for w in widths]).T
        self.x = np.log(self.j / 21.6)
        self.deg = 1
        self.design = lambda j: np.vander(np.log(j / 21.6), self.deg + 1, increasing=True)
        X = self.design(self.j)
        self.X = X
        self.A = np.linalg.pinv(X)
        self.Q = np.eye(len(X)) - X @ self.A
        g = lambda c, w: np.exp(-4 * np.log(2) * ((self.j - c) / w) ** 2)
        self.T = g(self.c[:, None], self.w[:, None])
        u = self.T @ self.Q
        self.norm = np.linalg.norm(u, axis=1)
        self.bank = (u / self.norm[:, None]).T.copy()
        self.project = self.T @ self.A.T

    def fit(self, psd, threshold):
        p = psd[:, self.s].astype("f8")
        ok = np.isfinite(p).all(1) & (p > 0).all(1)
        p[~ok] = 1.0
        y = np.log(p) - bias
        s = y @ self.bank
        best = np.argmax(s, axis=1)
        score = s[np.arange(len(y)), best]
        c = self.c[best]
        w = self.w[best]
        a = score / self.norm[best]
        valid = ok & (c >= self.mn) & (c <= self.mx)
        smooth = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
        maxima = (smooth[:, 1:-1] > smooth[:, :-2]) & (smooth[:, 1:-1] >= smooth[:, 2:])
        near = np.arange(-1, 2)[None, :] + c[:, None] - self.j[0] - 2
        loc = (
            (near >= 0)
            & (near < maxima.shape[1])
            & maxima[np.arange(len(p))[:, None], near.clip(0, maxima.shape[1] - 1)]
        ).any(1)
        hit = valid & loc & (score > threshold)
        i = np.flatnonzero(hit)
        pars = np.full((len(i), len(fields)), np.nan)
        if len(i):
            b = y[i] @ self.A.T - self.project[best[i]] * a[i, None]
            bg = np.exp((self.design(c[i]) * b).sum(1))
            rel = np.expm1(a[i])
            extra = np.exp(b @ self.X.T) * np.expm1(self.T[best[i]] * a[i, None])
            area = trapezoid(extra, dx=1 / 360, axis=1)
            pars = np.column_stack(
                [c[i] / 360, w[i] / 360, a[i], rel, bg, bg * (1 + rel), bg * rel, area, score[i]]
            )
            assert np.isfinite(pars).all() and np.all(pars > 0)
        # status 0 invalid, 1 below threshold, 2 guard, 3 no local max, 4 detected
        status = np.where(
            ~ok, 0, np.where(score <= threshold, 1, np.where(~valid, 2, np.where(~loc, 3, 4)))
        ).astype("u1")
        assert np.array_equal(status == 4, hit)
        return status, pars, score


models = {name: Model(name) for name in ["low", "target"]}
# Independently calibrated 99th percentile cutoffs for single and pooled spectra.
single = {"low": 2.6812108815743887, "target": 3.1296340174358326}
pooled = {"low": 1.404428729235575, "target": 1.7149086699913432}


def detect(psd, thresholds):
    hits = []
    for name in ["low", "target"]:
        status, pars, _ = models[name].fit(psd, thresholds[name])
        assert (status > 0).all()
        hits.append(status == 4)
    low, target = hits
    return np.column_stack([low, target, low & target]), pars


def null_spectra(seed, tr, n, background):
    """Simulate 360 s windows from a peak-free spectrum."""
    rng = np.random.default_rng(seed)
    nt = round(360 / tr)
    taps = dpss(nt, 2, Kmax=3, sym=False)
    j = np.arange(nt + 1) / 2
    if background == "knee":
        power = (1 + (j / 16) ** 2) ** (-0.8)
    else:
        power = ((j + 1) / 22) ** (-background)
    z = np.linspace(-1, 1, nt)
    result = []
    for i in range(0, n, 512):
        v = rng.standard_normal((min(n - i, 512), nt * 2))
        x = irfft(rfft(v) * np.sqrt(power), axis=1)[:, nt // 2 : nt // 2 + nt]
        x = x - x.mean(1)[:, None] - ((x @ z) / (z @ z))[:, None] * z
        result.append(
            sum(np.abs(rfft(x * t, axis=1)[:, 1:73]) ** 2 * (2 * tr / (t @ t)) for t in taps) / 3
        )
    return np.vstack(result)


def calibrate():
    backgrounds = [0, 1, 2, "knee"]
    for count, seed, n in [(1, 976600, 10000), (4, 193500, 5000)]:
        cutoff = {key: 0.0 for key in models}
        for tr in [0.8, 0.72]:
            for bg in backgrounds:
                seed += 1
                p = null_spectra(seed, tr, n * count, bg)
                if count == 4:
                    p = np.exp(np.log(p.reshape(n, 4, 72)).mean(1))
                for key, model in models.items():
                    scores = model.fit(p, np.inf)[-1]
                    cutoff[key] = max(cutoff[key], np.quantile(scores, 0.99))
        print(count, "scan(s)", cutoff)
    # Independent single-scan simulations reported in Supplementary Table S4.
    for tr, seed in [(0.8, 976609), (0.72, 976624)]:
        for j, bg in enumerate(backgrounds):
            p = null_spectra(seed + j, tr, 5000, bg)
            hits, _ = detect(p, single)
            print(tr, bg, "target detection rate", hits[:, 1].mean())


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        calibrate()
