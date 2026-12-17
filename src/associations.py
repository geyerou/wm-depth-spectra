"""Partial correlations for signed regional differences and matched depths."""

import numpy as np
import pandas as pd
from analyse import B as K
from analyse import depth
from analyse import names as labels
from interaction import adjust, weights
from scipy.interpolate import BSpline


def site_stats(C, target, wt):
    # Weighted cross-products, one projection per cohort and grid point. Recover raw residual sums.
    assert np.isfinite(C).all() and np.isfinite(target).all()
    norm = np.linalg.norm(C, axis=0)
    C = C[:, norm > 0] / norm[norm > 0]
    assert np.linalg.matrix_rank(C) == C.shape[1]
    Q = np.linalg.qr(C, mode="reduced")[0]
    base = target.mean(0)
    target = target - base
    sd = target.std(0)
    target = target / sd
    p = Q.shape[1]
    L = target.shape[1]
    tri = np.triu_indices(p)
    a1 = Q[:, tri[0]] * Q[:, tri[1]]
    a2 = (Q[:, :, None] * target[:, None, :]).reshape(len(Q), -1)
    # Variances and cross-products with the structural measure.
    a3 = np.c_[target * target, target[:, :1] * target[:, 1:]]

    v = wt @ np.c_[a1, a2, a3]
    t = a1.shape[1]
    u = t + p * L
    gram = np.empty((len(wt), p, p))
    gram[:, tri[0], tri[1]] = v[:, :t]
    gram[:, tri[1], tri[0]] = v[:, :t]
    rhs = v[:, t:u].reshape(len(wt), p, L)
    fit = (
        np.linalg.pinv(gram, rcond=1e-10, hermitian=True) @ rhs
        if np.any((C != 0).sum(0) < 20)
        else np.linalg.solve(gram, rhs)
    )
    ss = v[:, u : u + L] - np.sum(rhs * fit, 1)
    xy = v[:, u + L : u + L + 7] - np.sum(rhs[:, :, :1] * fit[:, :, 1:8], 1)
    xx = np.repeat(ss[:, 0:1], 7, axis=1)
    yy = ss[:, 1:8]
    assert np.all(xx > 0) and np.all(yy > 0)
    return np.stack([xx * sd[0] ** 2, yy * sd[1:8] ** 2, xy * sd[0] * sd[1:8]])


def inference(r):
    f = np.arctanh(r)
    sd = f[1:].std(0, ddof=1)
    stat = f[0] / sd
    dev = abs((f[1:] - f[0]) / sd)
    point = (1 + (dev >= abs(stat)).sum(0)) / (K + 1)
    q = np.sort(dev, 0)[1899]
    mx = dev.max(1)
    within = (1 + (mx[:, None, :] >= abs(stat)).sum(0)) / (K + 1)
    crit = np.sort(mx, 0)[1899]
    allmax = mx.max(1)
    allp = (1 + (allmax[:, None, None] >= abs(stat)).sum(0)) / (K + 1)
    band = np.sort(allmax)[1899]
    info = {
        "R": r[0],
        "P": point,
        "Lo": np.tanh(f[0] - q * sd),
        "Hi": np.tanh(f[0] + q * sd),
        "WithinP": within,
        "WithinLo": np.tanh(f[0] - crit * sd),
        "WithinHi": np.tanh(f[0] + crit * sd),
        "FamilyP": allp,
        "SimLo": np.tanh(f[0] - band * sd),
        "SimHi": np.tanh(f[0] + band * sd),
    }
    return info, allmax


def associations(z, draws, out):
    g = z["g"]
    a = z["age"]
    fd = z["fd"].mean(1)
    sex = z["sex"]
    wt = np.stack([np.bincount(v, minlength=len(g)) for v in draws]).astype(float)
    cov = []
    for c, k in enumerate([5, 5, 8]):
        sel = g == c
        aa = a[sel]
        knots = np.r_[
            [aa.min()] * 4, np.quantile(aa, np.linspace(0, 1, k - 2)[1:-1]), [aa.max()] * 4
        ]
        age = BSpline.design_matrix(aa, knots, 3).toarray()
        cov.append((sel, np.c_[age, sex[sel], fd[sel]], np.ascontiguousarray(wt[:, sel])))
    gaps = []
    local = []
    for tag in ["Base", "Joint", "JointCore", "Rest2"]:
        x = z["structure"]
        y = z["y"][:, 0].mean(1)
        extra = None
        d = depth
        if tag == "Rest2":
            y = z["y"][:, 0, 2:].mean(1)
        if tag == "Joint":
            extra = z["adjustment"]
        if tag == "JointCore":
            keep = (d >= 0.1) & (d < 0.9)
            d = d[keep]
            v = z["restricted"][:, keep]
            x, extra, y = v[:, :, 0], v[:, :, 1:5], v[:, :, 5:]
        w = weights(d)
        for regional in [True, False]:
            if not regional and tag in ("Joint", "JointCore"):
                continue
            if regional and tag == "Rest2":
                continue
            moments = []
            for j in [-1] if regional else range(len(d)):
                xx = x @ w[-1] if regional else x[:, j]
                yy = np.einsum("ndm,d->nm", y, w[-1]) if regional else y[:, j]
                nuisance = []
                if not regional:
                    nuisance.append((x @ w[0])[:, None])
                if extra is not None:
                    nuisance.extend([np.einsum("ndm,d->nm", extra, v) for v in w[[0, -1]]])
                target = np.c_[xx, yy]
                sums = 0
                for sel, base, frequency in cov:
                    design = np.column_stack([base] + [v[sel] for v in nuisance])
                    sums += site_stats(design, target[sel], frequency)
                moments.append(sums)
            xx, yy, xy = np.stack(moments, axis=2)
            r = xy / np.sqrt(xx * yy)
            info, _ = inference(r)
            if regional:
                adj = adjust(info["P"][0])
                for i, label in enumerate(labels):
                    gaps.append(
                        dict(
                            Model=tag,
                            Metric=label,
                            AdjP=adj[i],
                            **{k: v[0, i] for k, v in info.items()},
                        )
                    )
            else:
                for i, label in enumerate(labels):
                    local.append(
                        pd.DataFrame(
                            dict(
                                Model=tag,
                                Metric=label,
                                Depth=d,
                                **{k: v[:, i] for k, v in info.items()},
                            )
                        )
                    )
    pd.DataFrame(gaps).to_csv(out / "gap.csv", index=False)
    pd.concat(local).to_csv(out / "depth_correlations.csv", index=False)
