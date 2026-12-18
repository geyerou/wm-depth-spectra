"""Extract participant profiles from registered HCP images and four resting-state scans."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from depth import SHAPE, mapping
from peaks import detect, pooled, single
from scipy.sparse import csr_matrix
from spectra import compute, names
from threadpoolctl import threadpool_limits


def scans(paths, grid, xyz, tr):
    frames = round(360 / tr)
    for path in paths:
        img = nib.load(path)
        assert img.shape[:3] == SHAPE and np.allclose(img.affine, grid.affine, atol=1e-5, rtol=0)
        assert np.isclose(img.header.get_zooms()[3], tr)
        start = (img.shape[3] - frames) // 2
        if start < 0:
            raise ValueError("Scan shorter than 360 seconds")
        data = np.asarray(img.dataobj[..., start : start + frames], dtype="f4")
        yield np.ascontiguousarray(data[tuple(xyz.T)])


def valid(v):
    return np.isfinite(v).all(1) & (np.ptp(v, axis=1) > 0) & (v.mean(1, dtype=float) > 0)


def load_native(path, ref, index):
    im = nib.load(path)
    assert im.shape == ref.shape and np.allclose(im.affine, ref.affine, atol=1e-4, rtol=0)
    return im.get_fdata(dtype=np.float32).ravel()[index].astype(float)


def structural(paths, ref, depth, projection):
    index = np.flatnonzero(np.isfinite(depth))
    t1, t2, field = [load_native(path, ref, index) for path in paths]
    ok = (t1 > 0) & (t2 > 0) & np.isfinite(t1) & np.isfinite(t2)
    ratio = np.log(np.divide(t1, t2, out=np.full_like(t1, np.nan), where=ok))
    sample = ratio[ok & (depth[index] >= 0.02)]
    med = np.median(sample)
    mad = np.median(abs(sample - med)) * 1.4826
    assert mad > 0
    values = np.column_stack(
        [np.minimum(ratio, med + 5 * mad), np.log(np.where(field > 0, field, np.nan))]
    )
    w = projection[:, index]
    return average(w, values)


def average(w, x):
    good = np.isfinite(x)
    den = w @ good.astype(float)
    return np.divide(w @ np.where(good, x, 0.0), den, out=np.full_like(den, np.nan), where=den > 0)


def measured_spectra(w, psd):
    """Average within bins before integrating over thirds and sixths (Figs. 1, 4)."""
    centres = np.arange(2, 100) * 0.01 + 0.005

    def bands(n):
        edges = np.linspace(0, 1, n + 1)
        lengths = np.maximum(
            0,
            np.minimum(centres + 0.005, edges[1:, None])
            - np.maximum(centres - 0.005, edges[:-1, None]),
        )
        return lengths / lengths.sum(1, keepdims=True)

    mass = np.asarray(w.sum(0)).ravel()
    voxel = (w @ (np.vstack([bands(3), bands(6)]) / mass).T).T
    np.testing.assert_allclose(voxel.sum(1), 1)
    return voxel @ psd


def main_profiles(m, rows, ptr, flat, mult, D, values, means, paths, seg, psd):
    # Bin only valid two-ended paths. The sparse weights count subvoxels, not streamlines.
    depth = D.ravel().astype(float)
    pr = csr_matrix((mult.astype(float) / 512, flat, ptr), shape=(len(ptr) - 1, depth.size))[rows]
    pr.data[~np.isfinite(depth[pr.indices])] = 0
    pr.eliminate_zeros()
    bins = np.minimum((100 * depth[pr.indices]).astype("i4"), 99)
    weights = csr_matrix((pr.data.copy(), bins, pr.indptr.copy()), shape=(len(rows), 100))
    weights.sum_duplicates()
    np.testing.assert_array_equal(np.asarray(weights.sum(1)).ravel(), m["valid"][rows])
    ratio = means / np.median(means, axis=1, keepdims=True)
    keep = (ratio >= 0.10).all(0)
    strict = (ratio >= 0.20).all(0)

    def functional(mask, start):
        w = weights[mask, start:]
        den = np.asarray(w.sum(0)).ravel()
        assert den.min() > 0
        return np.stack([w.T @ v[mask] / den[:, None] for v in values])

    extended = functional(keep, 1)
    y = np.stack([extended[:, 1:], functional(strict, 2)])
    # Single-voxel influence on each of the six depth means.
    w = m["w6"][rows[keep]].astype(float)
    w /= w.sum(0)
    power = values[:, keep, 0]
    level = power @ w
    influence = w * (power[:, :, None] - level[:, None, :]) / (1 - w) / level[:, None, :]
    flags = np.abs(100 * influence).max((1, 2)) >= 10
    anatomy = structural(paths, seg, depth, pr)
    tissue = np.column_stack([m["wm"][rows], m["ctx"][rows], m["vent"][rows] + m["otherCSF"][rows]])
    native_cov = np.column_stack([anatomy, tissue])
    cov = average(weights[keep, 2:].T, native_cov[keep])
    wm90 = keep & (m["wm"][rows] >= 0.9)
    restricted = average(weights[wm90, 2:].T, np.column_stack([native_cov, values.mean(0)])[wm90])
    assert np.isfinite(cov).all() and np.isfinite(y).all() and np.isfinite(restricted).all()
    regional = measured_spectra(weights[keep, 2:], psd[keep])
    return {
        "spectra": regional[:, :169],
        # S13 needs mean log power below the 33.3 mHz background fit as well.
        "log_mt_low": regional[:3, 169:],
        "y": y,
        "bin01": extended[:, 0],
        "flag10": flags,
        "structure": cov[:, 0],
        "adjustment": cov[:, 1:],
        "restricted": restricted,
    }


def peak_profiles(w, psds, values, means):
    weights = w / w.sum(0)
    rates = []
    counts = []
    measures = []
    series = []
    for p, v in zip(psds, values):
        hit, params = detect(p, single)
        counts.append([len(p), hit[:, 1].sum()])
        rates.append(weights.T @ hit)
        measures.append(average(weights[hit[:, 1]].T, params[:, [0, 1, 6, 7]]))
        series.append(np.column_stack([v, hit[:, 1:]]))
    geometric = np.exp(sum(np.log(p.astype(float)) for p in psds) / 4)
    both, _ = detect(geometric, pooled)
    relative = means / np.median(means, axis=1, keepdims=True)
    contrasts = []
    for floor in [0.10, 0.20]:
        u = w * (relative >= floor).all(0)[:, None]
        u /= u.sum(0)
        delta = (u[:, :2].sum(1) - u[:, -2:].sum(1)) / 2
        contrasts.append([delta @ v for v in series])
    return {
        "rates": rates,
        "pooled": weights.T @ both,
        "measures": measures,
        "counts": counts,
        "contrasts": contrasts,
    }


def extract(args):
    seg = nib.load(args.labels)
    warp = nib.load(args.warp)
    h = float(seg.header.get_zooms()[0])
    assert np.allclose(seg.affine[:3, :3], np.diag([-h, h, h]))
    assert np.allclose(warp.affine[:3, :3], np.diag([-2, 2, 2]))
    assert np.allclose(seg.affine[:3, 3], warp.affine[:3, 3])
    assert warp.header.get_intent()[0] == "fnirt disp field"
    D, m, ptr, flat, mult = mapping(np.asarray(seg.dataobj, dtype="i2"), warp.get_fdata(), h)
    rows = np.flatnonzero((m["wm"] >= 0.8) & (m["valid"] > 0))
    data = list(scans(args.scans, warp, m["xyz"][rows], args.tr))
    common = np.logical_and.reduce([valid(v) for v in data])
    rows = rows[common]
    assert len(rows) > 0
    means = []
    values = []
    psds = []
    mean_psd = 0.0
    for run in data:
        v = run[common]
        means.append(v.mean(1, dtype=float))
        metrics, p, welch = compute(v, args.tr)
        if args.anatomy:
            log_p = np.log(np.maximum(p, 1e-25))
            mean_psd += np.column_stack([p, welch, log_p[:, 11:], log_p[:, :11]]).astype(float) / 4
        values.append(metrics.astype("f4").astype(float))
        if args.peaks:
            psds.append(p)
    means = np.stack(means)
    result = {"features": names, "tr": args.tr}
    if args.anatomy:
        result.update(
            main_profiles(
                m, rows, ptr, flat, mult, D, np.stack(values), means, args.anatomy, seg, mean_psd
            )
        )
    if args.peaks:
        result.update(peak_profiles(m["w6"][rows].astype(float), psds, values, means))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--warp", required=True)
    parser.add_argument("--tr", required=True, type=float, choices=[0.72, 0.80])
    parser.add_argument("--scans", nargs=4, required=True)
    parser.add_argument("--anatomy", nargs=3, metavar=("T1", "T2", "BIAS"))
    parser.add_argument("--peaks", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Python assertions must be enabled")
    if len({Path(p).resolve() for p in args.scans}) != 4:
        parser.error("Four distinct scans are required")
    if not args.peaks and not args.anatomy:
        parser.error("Supply --anatomy or --peaks")
    if args.out.exists():
        parser.error("Output exists")
    with threadpool_limits(limits=1):
        data = extract(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as f:
        np.savez(f, **data)
