"""Ventricular-to-cortical depth in native white matter and fractional volume on the fMRI grid."""

import ctypes as ct
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.linalg import cg

SHAPE = (91, 109, 91)

WM = [
    2,
    41,
    *range(159, 163),
    192,
    219,
    223,
    *range(250, 256),
    5001,
    5002,
    *range(3000, 3036),
    *range(4000, 4036),
    *range(3100, 3182),
    *range(4100, 4182),
    3201,
    *range(3203, 3208),
    4201,
    *range(4203, 4208),
    177,
    703,
    77,
]
VENT = [4, 5, 43, 44]
CTX = [*range(1000, 1036), *range(2000, 2036)]
V, C, N = -1, -2, -3


def geometry(lab):
    """6-connected components and neighbours ordered x-, x+, y-, y+, z-, z+."""
    w = np.isin(lab, WM)
    v = np.isin(lab, VENT)
    c = np.isin(lab, CTX)
    labels, n = ndi.label(w)
    both = np.intersect1d(
        np.unique(labels[ndi.binary_dilation(v)]), np.unique(labels[ndi.binary_dilation(c)])
    )
    both = both[both > 0]
    keep = np.isin(labels, both)
    xyz = np.argwhere(keep).astype(np.int32)
    assert xyz.min() >= 1 and np.all(xyz.max(axis=0) < np.array(lab.shape) - 1)
    index = np.full(w.shape, N, np.int32)
    index[keep] = np.arange(len(xyz), dtype=np.int32)
    index[v] = V
    index[c] = C
    nb = np.empty((len(xyz), 3, 2), np.int32)
    for k in range(3):
        for j, offset in enumerate((-1, 1)):
            q = xyz.copy()
            q[:, k] += offset
            nb[:, k, j] = index[tuple(q.T)]
    qc = {
        "wm_voxels": int(w.sum()),
        "components": int(n),
        "components_touching_both": len(both),
        "voxels_touching_both_components": len(xyz),
        "excluded_voxels": int(w.sum() - len(xyz)),
        "vent_faces": int((nb == V).sum()),
        "cortex_faces": int((nb == C).sum()),
        "label77_total": int((lab == 77).sum()),
        "label77_in_domain": int(((lab == 77) & keep).sum()),
    }
    return xyz, nb, qc


def solve(nb):
    """Solve for u=1-phi to retain small gradients near cortex. Cell-centred
    finite volumes. Endpoints at half-grid faces. All other interfaces insulated."""
    n = len(nb)
    nei = nb.reshape(n, 6)
    ii, jj = np.nonzero(nei >= 0)
    ii = ii.astype("int32")
    edges = sparse.csr_matrix((np.ones(len(ii)), (ii, nei[ii, jj])), shape=(n, n))
    diag = (nei >= 0).sum(1) + 2 * ((nei == V) | (nei == C)).sum(1)
    rhs = 2.0 * (nei == V).sum(1)
    mat = sparse.diags(diag, dtype=float, format="csr") - edges
    u, info = cg(
        mat, rhs, M=sparse.diags(1.0 / diag, format="csr"), atol=0, rtol=2.0e-13, maxiter=2000
    )
    if info != 0:
        raise RuntimeError("CG convergence failed")
    # Locally refine very small positive potentials not controlled by a global residual.
    for it in range(1201):
        avg = (edges @ u + rhs) / diag
        if np.all((u > 0) & (u < 1) & (np.abs(u - avg) < 2.0e-10 * np.minimum(u, 1 - u))):
            break
        u = avg
    else:
        raise RuntimeError("Relative cell balance failed")
    qc = {
        "relative_residual": float(np.linalg.norm(mat @ u - rhs) / np.linalg.norm(rhs)),
        "max_local_relative_error": float(np.max(np.abs(u - avg) / np.minimum(u, 1 - u))),
        "refinement_steps": it,
        "min_u": float(u.min()),
        "max_u": float(u.max()),
    }
    return u, qc


def vectorfield(nb, u):
    # normal components of grad(u) on lower/upper voxel faces in voxel units
    f = np.empty(nb.shape, np.float64)
    for k in range(3):
        for j in range(2):
            b = nb[:, k, j]
            df = np.where(b >= 0, u[b.clip(min=0)] - u, np.where(b == N, 0, 2 * ((b == V) - u)))
            f[:, k, j] = df * (2 * j - 1)
    return np.moveaxis(f, -1, 0).copy()


def balanced_field(nb):
    """Same Dirichlet/Neumann system, store the smaller potential near each boundary
    to avoid rounding a weak gradient to zero when u is close to 1.
    In a complemented cell store z=1-u. Across the partition use 1-z_neighbor.
    """
    from scipy import sparse
    from scipy.sparse.linalg import cg

    n = len(nb)
    b = nb.reshape(n, 6)
    ii, jj = np.nonzero(b >= 0)
    ii = ii.astype(np.int32)
    neigh = b[ii, jj]
    edge = sparse.csr_matrix((np.ones(len(ii)), (ii, neigh)), shape=(n, n))
    v = (b == V).sum(1)
    c = (b == C).sum(1)
    diag = (b >= 0).sum(1) + 2 * (v + c)
    A = sparse.diags(diag, dtype=float, format="csr") - edge
    u, code = cg(
        A, 2.0 * v, M=sparse.diags(1.0 / diag, format="csr"), atol=0, rtol=2.0e-13, maxiter=2000
    )
    assert code == 0
    swap = u > 0.5
    cross = swap[ii] != swap[neigh]
    signed = sparse.csr_matrix((np.where(cross, -1.0, 1.0), (ii, neigh)), shape=(n, n))
    rhs = 2.0 * np.where(swap, c, v) + np.bincount(ii[cross], minlength=n)
    z = np.where(swap, 1 - u, u)
    for _ in range(4500):
        a = (signed @ z + rhs) / diag
        if np.all((z > 0) & (z < 1) & (np.abs(z - a) < 2.0e-10 * z)):
            break
        z = a
    else:
        raise RuntimeError("Complemented solution failed cell residual check")
    residual = np.linalg.norm(A @ np.where(swap, 1 - z, z) - 2 * v) / np.linalg.norm(2 * v)
    assert residual < 1e-10
    f = np.empty((2, n, 3), float)
    for k in range(3):
        for j in range(2):
            ids = nb[:, k, j]
            p = ids.clip(min=0)
            other = np.where(swap == swap[p], z[p], 1 - z[p])
            field = np.where(
                ids >= 0, other - z, np.where(ids == N, 0.0, 2.0 * (((ids == V) ^ swap) - z))
            )
            f[j, :, k] = field * (2 * j - 1) * np.where(swap, -1.0, 1.0)
    return f, {"relative_residual": float(residual)}


def candidate_voxels(w, wm, h):
    """Bounding-box test from displacement extrema on each surrounding 3x3x3 neighbourhood.
    Any trilinear sample in a target voxel lies within these conservative bounds."""
    sums = wm.astype(np.int32)
    for k in range(3):
        sums = np.cumsum(sums, axis=k, dtype=np.int32)
    sums = np.pad(sums, ((1, 0),) * 3)
    lo = []
    hi = []
    for d in range(3):
        shift = w[..., d].astype(float)
        ctr = np.arange(SHAPE[d]).reshape(tuple(-1 if i == d else 1 for i in range(3))) * 2
        start = np.floor((ctr - 1 + ndi.minimum_filter(shift, 3)) / h + 0.5 - 1e-5)
        stop = np.floor((ctr + 1 + ndi.maximum_filter(shift, 3)) / h + 0.5 + 1e-5) + 1
        lo.append(np.clip(start, 0, wm.shape[d]).astype(np.int32))
        hi.append(np.clip(stop, 0, wm.shape[d]).astype(np.int32))
    counts = np.zeros(SHAPE, np.int32)
    for flag in np.ndindex(2, 2, 2):
        counts += (-1) ** (3 - sum(flag)) * sums[tuple((lo, hi)[j][k] for k, j in enumerate(flag))]
    assert counts.min() >= 0
    return np.argwhere(counts > 0)


suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
lib = ct.CDLL(str(Path(__file__).with_name("kernels" + suffix)))
I = ct.c_int
D = ct.c_double


def ar(dtype):
    return np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")


lib.trace.argtypes = [I, ar("i4"), ar("f8"), I, I, I, ar("f8")]
lib.trace.restype = None
lib.project.argtypes = [
    I,
    ar("i4"),
    ar("f8"),
    ar("i4"),
    D,
    ar("i2"),
    ar("u1"),
    ar("f8"),
    ar("f8"),
    I,
    ar("i4"),
    ar("i4"),
    ar("u2"),
    ar("u2"),
    ar("f8"),
]
lib.project.restype = I
CLASS = np.zeros(32768, "u1")
CLASS[WM] = 1
CLASS[CTX] = 2
CLASS[VENT] = 3
CLASS[[14, 15, 24]] = 4
CLASS[[10, 11, 12, 13, 17, 18, 26, 28, 49, 50, 51, 52, 53, 54, 58, 60]] = 5
names = ["wm", "ctx", "vent", "otherCSF", "deepGM", "label77", "valid", "valid77"]


def trace(nb, f, parts=3):
    assert nb.dtype == np.int32 and nb.shape == (len(nb), 3, 2) and f.shape == (2, len(nb), 3)
    assert np.isfinite(f).all() and nb.max() < len(nb) and nb.min() >= -3
    ll = np.empty((len(nb), 2))
    lib.trace(len(nb), np.ascontiguousarray(nb), np.ascontiguousarray(f), 0, len(nb), parts, ll)
    return ll


def integrate(pts, w, lab, h, depth, arc):
    n = len(pts)
    assert w.shape == (91, 109, 91, 3) and lab.shape == depth.shape == arc.shape and lab.min() >= 0
    ptr = np.empty(n + 1, "i4")
    shape = np.array(lab.shape, "i4")
    pts = np.ascontiguousarray(pts, "i4")
    assert pts.shape == (n, 3)
    for size in [64, 128, 256, 512]:
        count = np.zeros((n, 14), "u2")
        stats = np.empty((n, 3))
        cap = n * size
        flat = np.empty(cap, "i4")
        mult = np.empty(cap, "u2")
        total = lib.project(
            n, pts, w, shape, h, lab, CLASS, depth, arc, cap, ptr, flat, mult, count, stats
        )
        if total != -3:
            break
    if total < 0:
        raise RuntimeError("projection error " + str(total))
    mask = count[:, 0] > 0
    ptr = np.r_[np.int32(0), ptr[1:][mask]]
    count = count[mask]
    stats = stats[mask]
    assert ptr[-1] == total and np.all(np.diff(ptr) > 0)
    flat = flat[:total]
    mult = mult[:total]
    assert (mult > 0).all() and np.array_equal(np.add.reduceat(mult, ptr[:-1]), count[:, 0])
    assert np.all(count[:, :5].sum(1) <= 512) and (count[:, 6] <= count[:, 0]).all()
    assert np.array_equal(count[:, 8:].sum(1), count[:, 6])
    ans = {s: count[:, i].astype("f4") / 512 for i, s in enumerate(names)}
    ans.update(
        xyz=pts[mask].astype("i2"),
        w6=count[:, 8:].astype("f4") / 512,
        mean=stats[:, 0].astype("f4"),
        sd=stats[:, 1].astype("f4"),
        length_mm=stats[:, 2].astype("f4"),
    )
    return ans, ptr, flat, mult


def mapping(lab, warp, h):
    if lab.ndim != 3 or lab.dtype != np.int16 or lab.min() < 0 or lab.size > 2**31 - 1:
        raise ValueError("Expected non-negative native labels on a 3D grid")
    if warp.shape != (*SHAPE, 3) or not np.isfinite(warp).all() or not (0 < h <= 2):
        raise ValueError("Invalid HCP displacement field or native voxel size")
    lab = np.ascontiguousarray(lab)
    warp = np.ascontiguousarray(warp, dtype=float)
    xyz, nb, _qc = geometry(lab)
    try:
        u, err = solve(nb)
        f = vectorfield(nb, u)
    except RuntimeError as ex:
        if "Relative cell balance" not in str(ex):
            raise
        f, err = balanced_field(nb)
    assert err["relative_residual"] < 1e-10
    lengths = trace(nb, f)
    good = np.isfinite(lengths).all(1)
    depth = np.full(lab.shape, np.nan)
    arc = np.full(lab.shape, np.nan)
    loc = tuple(xyz[good].T)
    total = lengths[good].sum(1)
    depth[loc] = lengths[good, 0] / total
    arc[loc] = total * h
    assert np.all((depth[loc] > 0) & (depth[loc] < 1))
    points = candidate_voxels(warp, CLASS[lab] == 1, h)
    mesh, ptr, flat, mult = integrate(points, warp, lab, h, depth, arc)
    # The original fine-bin assignment used native depth stored as float32.
    return depth.astype("f4"), mesh, ptr, flat, mult
