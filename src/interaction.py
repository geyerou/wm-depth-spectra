"""Fixed-basis age-by-depth tests and the ten functional specifications in Table S2."""

import numpy as np
import pandas as pd
from analyse import depth, names, resample
from scipy.interpolate import BSpline
from statsmodels.stats.multitest import multipletests


def basis(x, grid, low, high):
    knots = np.r_[[low] * 4, np.quantile(x, np.linspace(0, 1, 6)[1:-1]), [high] * 4]
    bs = BSpline(knots, np.eye(8)[:, 1:], 3)
    return bs(x), bs(grid)


def weights(d):
    bands = [(0, 1), (0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1)]
    w = np.stack(
        [np.clip(np.minimum(d + 0.005, h) - np.maximum(d - 0.005, l), 0, 0.01) for l, h in bands]
    )
    w = w / w.sum(1, keepdims=True)
    return np.vstack([w, w[1] - w[3]])


def adjust(p):
    out = p.copy()
    for idx, method in [([3, 6], "holm"), ([1, 2, 4, 5], "fdr_bh")]:
        out[idx] = multipletests(p[idx], method=method)[1]
    return out


def solveblock(X, Y, draw):
    gram = X.transpose(0, 2, 1) @ X
    rhs = X.transpose(0, 2, 1) @ Y
    n, _, p = X.shape
    out = []
    for start in range(0, len(draw), 200):
        w = np.array([np.bincount(j, minlength=n) for j in draw[start : start + 200]], float)
        xx = (w @ gram.reshape(n, -1)).reshape(-1, p, p)
        xy = (w @ rhs.reshape(n, -1)).reshape(-1, p, Y.shape[-1])
        out.append(np.linalg.solve(xx, xy))
    return np.concatenate(out)


def fit(z, draws, tag, y, d, who=None, drop=None, anatomy=False):
    if who is None:
        who = np.ones(len(z["age"]), bool)
    a, g, sex, fd = [z[k][who] for k in ["age", "g", "sex", "fd"]]
    n = len(a)
    keep = np.ones((n, 4), bool) if drop is None else ~drop[who]
    grid = np.unique(np.r_[np.linspace(a.min(), a.max(), 81), 21, 22, 23, 35, 36, 37, 38])
    T, G = basis(a, grid, 8, 90)
    G -= T.mean(0)
    D = np.linalg.qr(np.c_[np.ones(len(d)), basis(d, d, 0, 1)[0]])[0][:, 1:]
    cohort = np.eye(3)[g]
    X = np.c_[cohort, sex - 0.5]
    if not anatomy:
        mean_fd = ((fd * keep).sum(1) / keep.sum(1) - 0.16) / 0.1
        X = np.c_[X, cohort * mean_fd[:, None]]
        if tag == "FDquadratic":
            X = np.c_[X, cohort * mean_fd[:, None] ** 2]
    X = np.c_[X, T]
    if drop is not None:
        cycles = np.array(
            [[-0.5, -0.5, 0.25], [-0.5, 0.5, -0.25], [0.5, -0.5, -0.25], [0.5, 0.5, 0.25]]
        )
        H = np.concatenate([(fd / 0.1)[:, :, None], np.broadcast_to(cycles, (n, 4, 3))], 2)
        H -= (H * keep[:, :, None]).sum(1, keepdims=True) / keep.sum(1)[:, None, None]
        H = np.concatenate([H * (g[:, None, None] == i) for i in range(3)], 2)
        X = np.concatenate([H, np.repeat(X[:, None], 4, axis=1)], 2) * keep[:, :, None]
        assert np.allclose(X[:, :, :12].sum(1), 0)
        v = y[who]
    else:
        X = X[:, None]
        v = y[who].mean(1, keepdims=True)
    ix = draws if n == len(z["age"]) else resample(g)
    metrics = [0, 3, 6] if tag != "Reference" and not anatomy else list(range(v.shape[-1]))
    proj = (v[:, :, :, metrics].transpose(0, 1, 3, 2) @ D).reshape(n, X.shape[1], -1)
    if tag == "Reference":
        coef = []
        for sample in ix:
            b, _, rank, _ = np.linalg.lstsq(X[sample, 0], proj[sample, 0], rcond=None)
            assert rank == X.shape[-1]
            coef.append(b)
        co = np.stack(coef)
    else:
        co = solveblock(X, proj, ix)
    co = co[:, -7:, :].reshape(len(ix), 7, len(metrics), 7)
    rows = []
    for i, metric in enumerate(metrics):
        surf = G @ co[:, :, i] @ D.T
        est = surf[0]
        assert abs(est.mean(1)).max() < 1.0e-9
        mx = abs(surf[1:] - est).max((1, 2))
        stat = abs(est).max()
        peak = np.unravel_index(abs(est).argmax(), est.shape)
        row = {
            "Scenario": tag,
            "Metric": "log_t1t2" if anatomy else names[metric],
            "N": n,
            "MaxAbs": stat,
            "HalfWidth": np.sort(mx)[1899],
            "P": (1 + (mx >= stat).sum()) / len(ix),
            "MaxAge": grid[peak[0]],
            "MaxDepth": d[peak[1]],
        }
        if not anatomy:
            w = weights(d)[1:4]
            rr = (basis(a, [40.0, 80.0], 8, 90)[1] @ co[0, :, i] @ D.T) @ (w[0] - w[2])
            row.update(Runs=keep.sum(), Delta80v40=rr[1] - rr[0])
        rows.append(row)
    return pd.DataFrame(rows)


def tests(z, draws, out):
    y = z["y"][:, 0]
    a = z["age"]
    fd = z["fd"].mean(1)
    main = fit(z, draws, "Reference", y, depth)
    anatomical = fit(z, draws, "Structural", z["structure"][:, None, :, None], depth, anatomy=True)
    main["AdjP"] = adjust(main.P.to_numpy())
    anatomical["AdjP"] = anatomical.P
    pd.concat([main, anatomical]).to_csv(out / "tests.csv", index=False)
    results = [main.iloc[[0, 3, 6]].drop(columns="AdjP")]

    def run(tag, v=y, d=depth, **kwargs):
        results.append(fit(z, draws, tag, v, d, **kwargs))

    run("Q20", z["y"][:, 1])
    run("DropImpact", drop=z["flag10"])
    run("DropTop1pctFD", who=fd <= np.quantile(fd, 0.99))
    run("FDquadratic")
    run(
        "D01",
        np.concatenate([z["bin01"][:, :, None, :], y], axis=2),
        np.arange(1, 100) * 0.01 + 0.005,
    )
    run("Depth05to95", y[:, :, 3:-5], depth[3:-5])
    run("Depth05to100", y[:, :, 3:], depth[3:])
    run("Age10to85", who=(a >= 10) & (a <= 85))
    run("Age10to80", who=(a >= 10) & (a <= 80))
    pd.concat(results).to_csv(out / "sensitivity.csv", index=False)
