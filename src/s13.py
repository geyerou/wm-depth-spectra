"""Compute the curves and contrasts in Supplementary Fig. S13."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from threadpoolctl import threadpool_limits

import hrf
from analyse import depth, groups

EDGES = ((8, 15, 22), (22, 30, 38), (36, 45, 55, 65, 75, 90))
SHAPES = [(sd, "regional") for sd in (1.95, 2.45, 3.0)]
SHAPES += [(2.45, v) for v in ("no_dip", "deeper", "common")]


def read_profile(path, tr, w):
    with np.load(path, allow_pickle=False) as z:
        if "log_mt_low" not in z:
            raise ValueError("Rebuild the main profiles with the current profiles.py for S13")
        if not np.isclose(z["tr"], tr):
            raise ValueError("Profile TR does not match the cohort")
        s = z["spectra"][:3]
        log_psd = np.hstack([z["log_mt_low"], s[:, 108:]])
        values = w @ z["y"][0].mean(0)[:, [0, 3, 6]]
        values[:, 1] *= 1000  # Hz to mHz
        return np.hstack([s[:, :72], log_psd, values])


def pool(manifest):
    """Pair by age within each cohort and band. Keep the unpaired observation for evaluation."""
    data = pd.read_csv(manifest, usecols=["profile", "cohort", "age"])
    paths = [(manifest.parent / p).resolve() for p in data.profile]
    if len(set(paths)) != 877 or len(paths) != 877:
        raise ValueError("Expected the main manifest with 877 distinct profiles")
    # Each 0.01 bin contributes in proportion to its overlap with each third.
    edges = np.linspace(0, 1, 4)[:, None]
    w = np.maximum(
        0, np.minimum(depth + 0.005, edges[1:]) - np.maximum(depth - 0.005, edges[:-1])
    )
    w /= w.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(838502)
    age = data.age.to_numpy(float)
    fitting, evaluation, labels = [], [], []
    for cohort, edges, expected in zip(groups, EDGES, (177, 168, 532)):
        member = data.cohort.to_numpy() == cohort
        tr = 0.72 if cohort == "HCPY" else 0.80
        if member.sum() != expected or not np.all(
            (age[member] >= edges[0]) & (age[member] < edges[-1])
        ):
            raise ValueError("Check main cohort counts and age ranges")
        for lo, stop in zip(edges, edges[1:]):
            ids = np.flatnonzero(member & (age >= lo) & (age < stop))
            ids = ids[np.argsort(age[ids])]
            n = len(ids) // 2
            if n == 0:
                raise ValueError("Empty fitting group")
            take = np.arange(n) * 2 + rng.integers(0, 2, n)
            check = np.delete(ids, take)
            for subset, rows in ((ids[take], fitting), (check, evaluation)):
                rows.append(np.mean([read_profile(paths[i], tr, w) for i in subset], axis=0))
            labels.append((cohort, lo, stop - 1, age[check].mean(), tr))
    labels = pd.DataFrame(labels, columns=["cohort", "lo", "hi", "mean_age", "tr"])
    return labels, np.stack(fitting), np.stack(evaluation)


def fit(group, tr, shape, tau, keep):
    """Fit relative PSD errors, then match the mean log level of the arithmetic PSD."""
    models, coefficients = [], []
    for region, row in enumerate(group):
        mt, geo = row[:72], np.exp(row[72:144])
        design = hrf.basis(tr, hrf.parameters(region, *shape), tau)
        relative = design[:, 1:][:, keep].T / geo[keep, None]
        norm = np.linalg.norm(relative, axis=0)
        x = nnls(relative / norm, np.ones(keep.sum()), maxiter=100)[0] / norm
        x *= np.exp(np.log(mt[keep] / (x @ design)[1:][keep]).mean())
        models.append(x @ design)
        coefficients.append(x)
    return np.stack(models), np.stack(coefficients)


def predict(fitting, trs):
    """Select response and decay on eight groups, then fit outside the target band in the ninth."""
    candidates = list(product(SHAPES, (43, 75, 111)))
    loss = []
    for shape, tau in candidates:
        pred = np.stack([fit(g, tr, shape, tau, hrf.BAND)[0] for g, tr in zip(fitting, trs)])
        error = (np.log(pred[..., 1:]) - fitting[..., 72:144])[..., hrf.BAND]
        loss.append(error.var(axis=-1).mean(axis=1))
    loss = np.array(loss)
    predictions, changes = [], []
    for i, (group, tr) in enumerate(zip(fitting, trs)):
        score = np.delete(loss, i, axis=1).mean(axis=1)
        shape, tau = candidates[score.argmin()]
        model, coef = fit(group, tr, shape, tau, hrf.RETAIN)
        predictions.append(model)
        changes.append(perturb(tr, shape, tau, coef[0], model[0]))
    return np.stack(predictions), np.stack(changes)


def perturb(tr, shape, tau, weights, baseline):
    """Panel e. Change one weight or gamma parameter in inner white matter."""
    peak, dip, sd = hrf.parameters(0, *shape)
    design = hrf.basis(tr, (peak, dip, sd), tau)
    factors = [[0.90, 1, 1], [1, 1, 0.75], [1, 0.75, 1]]
    scaled = (weights * factors) @ design
    params = [(peak, dip + 0.2, sd), (peak + 1, dip, sd), (peak, dip, sd + 0.5)]
    changed = [weights @ hrf.basis(tr, p, tau) for p in params]
    return hrf.measures(np.vstack([scaled, changed])) - hrf.measures(baseline)


def summarise(out, labels, fitting, evaluation):
    model, changes = predict(fitting, labels.tr.to_numpy())
    observed = np.exp(evaluation[..., 72:144])
    spectra, contrasts = [], []
    for source, psd, values in [
        ("Observed", observed, evaluation[..., 144:]),
        ("Model", model[..., 1:], hrf.measures(model)),
    ]:
        # Centre each log spectrum before averaging with equal weights across age bands.
        log_psd = np.log(psd)
        centred = log_psd - log_psd[..., hrf.FREQ >= 120].mean(axis=-1, keepdims=True)
        residual = hrf.residual(psd)
        for kind, f, y in [
            ("log_relative", hrf.FREQ[hrf.BAND], centred[..., hrf.BAND]),
            ("residual", np.geomspace(100 / 3, 200, residual.shape[-1]), residual),
        ]:
            for region, curve in zip(hrf.REGIONS, y.mean(axis=0)):
                row = dict(region=region, display=kind, source=source, mHz=f, value=curve)
                spectra.append(pd.DataFrame(row))
        gap = values[:, 0] - values[:, 2]
        middle = values[:, 1, 1] - np.maximum(values[:, 0, 1], values[:, 2, 1])
        contrast = labels.drop(columns="tr").assign(
            source=source, power=gap[:, 0], f50=gap[:, 1], r60=gap[:, 2], middle_f50=middle
        )
        contrasts.append(contrast)
    pd.concat(spectra).to_csv(out / "spectra.csv", index=False)
    pd.concat(contrasts).to_csv(out / "contrasts.csv", index=False)
    settings = ["N -10%", "B -25%", "A -25%", "Dip +0.2", "Peak +1 s", "SD +0.5 s"]
    rows = []
    for name, delta in zip(settings, changes.transpose(1, 0, 2)):
        for measure, x in zip(["power", "f50", "r60"], delta.T):
            rows.append((name, measure, x.mean(), x.min(), x.max()))
    pd.DataFrame(rows, columns=["setting", "measure", "mean", "min", "max"]).to_csv(
        out / "sensitivity.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output directory")
    parser.add_argument("--manifest", type=Path, help="Main sample CSV for panels d–f")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    if args.manifest:
        pooled = pool(args.manifest)
    args.out.mkdir(parents=True)
    hrf.curves(args.out)
    if args.manifest:
        summarise(args.out, *pooled)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
