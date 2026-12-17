"""Peak detection on unthresholded sixths and session agreement at two signal floors."""

import numpy as np
import pandas as pd
from analyse import names


def icc(x):
    n = x.shape[0]
    u = x.mean(1, keepdims=True)
    r = x.mean(0, keepdims=True)
    m = r.mean(1, keepdims=True)
    msr = 2 * ((u - m) ** 2).sum((0, 1)) / (n - 1)
    msc = n * ((r - m) ** 2).sum((0, 1))
    mse = ((x - u - r + m) ** 2).sum((0, 1)) / (n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (msr - mse) / (msr + mse + 2 * (msc - mse) / n)


def summarise(z, out):
    rates = z["rates"].mean((0, 1))
    pooled = z["pooled"].mean(0)
    measures = np.nanmean(z["measures"], axis=(0, 1))
    n, hits = z["counts"].sum((0, 1))
    print("Single-scan target detections / voxel-scans:", hits, n, hits / n)
    pd.DataFrame(
        {
            "Layer": np.arange(1, 7),
            "low_rate": rates[:, 0],
            "target_rate": rates[:, 1],
            "double_rate": rates[:, 2],
            "pooled_low": pooled[:, 0],
            "pooled_target": pooled[:, 1],
            "pooled_double": pooled[:, 2],
            "centre_Hz": measures[:, 0],
            "width_Hz": measures[:, 1],
            "height": measures[:, 2],
            "area": measures[:, 3],
        }
    ).to_csv(out / "peaks.csv", index=False)
    x = z["contrasts"].reshape(len(z["g"]), 2, 2, 2, 9).mean(3).transpose(0, 2, 1, 3)
    estimate = icc(x)
    rng = np.random.default_rng(20261215)
    strata = [np.where(z["g"] == c)[0] for c in range(3)]
    boot = []
    for _ in range(20):
        ix = np.column_stack([rng.choice(ids, (100, len(ids))) for ids in strata])
        boot.append(icc(x[ix].transpose(1, 2, 0, 3, 4)))
    lo, hi = np.nanpercentile(np.concatenate(boot), [2.5, 97.5], axis=0)
    rows = []
    for i, floor in enumerate([10, 20]):
        for j, label in enumerate(names + ["target_rate", "double_rate"]):
            rows.append(
                {
                    "Floor": floor,
                    "Metric": label,
                    "ICC": estimate[i, j],
                    "Lo": lo[i, j],
                    "Hi": hi[i, j],
                }
            )
    pd.DataFrame(rows).to_csv(out / "repeatability.csv", index=False)
