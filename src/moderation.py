"""Cohort-specific age modification of structure–function slopes (Table S3)."""

import numpy as np
import pandas as pd
from analyse import B as K
from analyse import depth, groups
from analyse import names as labels
from interaction import adjust, weights
from scipy.interpolate import BSpline
from statsmodels.stats.multitest import multipletests


def curve(u, kn):
    return np.column_stack([u] + [np.maximum(u - t, 0) ** 3 - (1 - t) * u**3 for t in kn])


def fit(H, Y0, scale, w, p):
    norm = np.linalg.norm(H, axis=0)
    Q, U = np.linalg.qr(H / norm)
    assert np.linalg.cond(U) < 1e8
    rec = (np.linalg.inv(U) / norm[:, None])[-p:]
    m = Q.shape[1]
    tri = np.triu_indices(m)
    t = len(tri[0])
    rhs = (Q[:, :, None] * (Y0 - Y0.mean(0))[:, None, :]).reshape(len(Q), -1)
    v = w @ np.c_[Q[:, tri[0]] * Q[:, tri[1]], rhs]
    gram = np.empty((len(w), m, m))
    gram[:, tri[0], tri[1]] = v[:, :t]
    gram[:, tri[1], tri[0]] = v[:, :t]
    rhs = v[:, t:].reshape(len(w), m, 7)
    risky = (Q**2).sum(1).max() > 0.90
    if risky:
        coef = np.linalg.pinv(gram, rcond=1e-10, hermitian=True) @ rhs
    else:
        try:
            coef = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            coef = np.linalg.pinv(gram, rcond=1e-10, hermitian=True) @ rhs
    return ((rec @ coef) * scale).transpose(0, 2, 1)


def wald(x):
    v = x[1:] - x[0]
    r = v - v.mean(0)
    cov = np.einsum("bdmi,bdmj->dmij", r, r) / (K - 1)
    u = np.concatenate([x[:1], v])
    return np.einsum("bdmi,dmij,bdmj->bdm", u, np.linalg.inv(cov), u)


def pv(x):
    return (1 + np.sum(x[1:] >= x[0], axis=0)) / (K + 1)


def moderation(z, draws, out):
    g = z["g"]
    a = z["age"]
    sex = z["sex"]
    fd = z["fd"].mean(1)
    wt = np.stack([np.bincount(v, minlength=len(g)) for v in draws]).astype(float)
    x = z["structure"]
    y = z["y"][:, 0].mean(1)
    W = weights(depth)
    results = []
    joint = 0

    def report(cohort, t, df):
        for name, s in [("Gap", t[:, 0]), ("Depth", t[:, 1:].mean(1))]:
            p = pv(s)
            corrected = adjust(p) if name == "Gap" else multipletests(p, method="holm")[1]
            for i, label in enumerate(labels):
                results.append(
                    {
                        "Cohort": cohort,
                        "Scope": name,
                        "Metric": label,
                        "DF": df,
                        "Wald": s[0, i],
                        "P": p[i],
                        "Corrected": corrected[i],
                    }
                )

    for c, group in enumerate(groups):
        sel = g == c
        aa = a[sel]
        k = [5, 5, 8][c]
        knots = np.r_[
            [aa.min()] * 4, np.quantile(aa, np.linspace(0, 1, k - 2)[1:-1]), [aa.max()] * 4
        ]
        age = BSpline.design_matrix(aa, knots, 3).toarray()
        base = np.c_[age, sex[sel], fd[sel]]
        u = (aa - aa.min()) / np.ptp(aa)
        p = [2, 2, 3][c]
        r = curve(u, np.quantile(u, np.arange(1, p) / p))
        r -= r.mean(0)
        gx = x[sel] @ W[0]
        gx -= gx.mean()
        frequency = np.ascontiguousarray(wt[:, sel])
        co = []
        for j in range(-1, len(depth)):
            if j < 0:
                xx = x[sel] @ W[-1]
                yy = np.einsum("ndm,d->nm", y[sel], W[-1])
                C = base
            else:
                xx = x[sel, j]
                yy = y[sel, j]
                C = np.c_[base, gx, gx[:, None] * r]
            norm = np.linalg.norm(C, axis=0)
            U, s, _ = np.linalg.svd(C[:, norm > 0] / norm[norm > 0], full_matrices=False)
            Q = U[:, s > s[0] * 1e-11]
            f = np.c_[xx, yy]
            res = f - Q @ (Q.T @ f)
            scale = res[:, 0].std() / res[:, 1:].std(0)
            xc = xx - xx.mean()
            H = np.c_[Q, xc, xc[:, None] * r]
            co.append(fit(H, yy, scale, frequency, p + 1))
        t = wald(np.stack(co, axis=1)[..., 1:])
        joint += t
        report(group, t, p)
    report("All", joint, 7)
    pd.DataFrame(results).to_csv(out / "moderation.csv", index=False)
    mx = joint[:, 1:].max((1, 2))
    p = pv(joint)
    rows = []
    for j, d in enumerate(depth, 1):
        for i, label in enumerate(labels):
            value = joint[0, j, i]
            rows.append(
                {
                    "Metric": label,
                    "D": d,
                    "Wald": value,
                    "P": p[j, i],
                    "FWER": (1 + (mx[1:] >= value).sum()) / (K + 1),
                }
            )
    pd.DataFrame(rows).to_csv(out / "depth_moderation.csv", index=False)
