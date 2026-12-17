"""Conditional bootstrap of fitted GAMM curves with fixed smoothing penalties."""

import numpy as np
import pandas as pd
from analyse import B, depth, groups, names
from interaction import weights
from scipy.linalg import solve

windows = [(10, 20), (24, 34), (40, 60), (60, 80), (80, 89)]
regions = ["Inner", "Middle", "Outer", "InnerMinusOuter", "InnerMinusMiddle", "MiddleMinusOuter"]
w = weights(depth)[1:4]
mix = np.vstack((w, w[0] - w[2], w[0] - w[1], w[1] - w[2]))


def csvout(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.13g")


def functional(z, draws, out):
    Z = out / "work" / "functional"
    O = out / "functional"
    wt = np.array([np.bincount(j, minlength=len(draws[0])) for j in draws], float)
    y = z["y"][:, 0].mean(1)
    order = [0, 3, 6, 1, 2, 4, 5]

    def binary(n):
        return np.fromfile(Z / (n + ".bin"), dtype="<f8")

    def run(k, wt, y):
        i = str(k + 1)
        tr = binary("train" + i).reshape(877, 98, -1)
        nc = tr.shape[-1]
        rho, *b = binary("coef" + i)
        b = np.array(b)
        U = binary("grid" + i).reshape(-1, 98, nc)
        W = binary("gradient" + i).reshape(U.shape)
        pen = binary("penalty" + i).reshape(nc, nc)
        eta = 392 / (392 + rho)
        xc = tr - eta * tr.mean(1, keepdims=True)
        gram = 4 * (tr.transpose(0, 2, 1) @ xc)
        rhs = 4 * np.einsum("ndj,nd->nj", xc, y[:, :, k])
        beta0 = solve(gram.sum(0) + pen, rhs.sum(0), assume_a="pos")
        err = np.max(abs(beta0 - b))
        pe = np.max(abs(U @ (beta0 - b)))
        print(names[k], "lambda", rho, "coef / function discrepancy", err, pe, flush=True)
        assert pe < 2e-6 and err < 1e-5

        # Exact frequency weights for repeated people, each copy has an independent intercept.
        tri = np.tril_indices(nc)
        half = np.ascontiguousarray(gram[:, tri[0], tri[1]])
        estimates = []
        for start in range(0, len(wt), 100):
            w = wt[start : start + 100]
            v = w @ half
            mat = np.empty((len(w), nc, nc))
            mat[:, tri[0], tri[1]] = v
            mat[:, tri[1], tri[0]] = v
            co = np.linalg.solve(mat + pen, (w @ rhs)[:, :, None])[:, :, 0]
            assert np.isfinite(co).all()
            estimates.append(co)
        bh = np.vstack(estimates)
        np.testing.assert_allclose(bh[0], b, rtol=1e-5, atol=1e-6)
        gam = pd.read_csv(O / f"A_{names[k]}.csv")
        t = gam.Age.unique()
        assert len(t) == len(U)
        qw = mix[:3]
        rows = []
        mats = {}
        for h, M in [("Estimate", U), ("Derivative", W)]:
            orig = M @ b
            np.testing.assert_allclose(orig, gam[h].to_numpy().reshape(orig.shape), atol=1e-9)
            regions = np.einsum("rs,asj->arj", qw, M)
            regions = np.concatenate([regions, (regions[:, 0] - regions[:, 2])[:, None]], axis=1)
            rv = (bh @ regions.reshape(-1, nc).T).reshape(len(bh), len(t), 4)
            q = np.sort(np.max(abs(rv[1:] - rv[0]), (1, 2)))[1899]
            lo, hi = np.quantile(rv[1:], [0.025, 0.975], axis=0)
            for j, r in enumerate(["Inner", "Middle", "Outer", "InnerMinusOuter"]):
                rows.append(
                    pd.DataFrame(
                        {
                            "Metric": names[k],
                            "Age": t,
                            "Region": r,
                            "Variable": h,
                            "Fit": rv[0, :, j],
                            "PointLo": lo[:, j],
                            "PointHi": hi[:, j],
                            "SimLo": rv[0, :, j] - q,
                            "SimHi": rv[0, :, j] + q,
                        }
                    )
                )
            dev = np.empty(B)
            mean = M.reshape(-1, nc).T.copy()
            sm = np.zeros(mean.shape[1])
            for j in range(0, B, 80):
                vals = (bh[1 + j : 1 + j + 80] - bh[:1]) @ mean
                dev[j : j + len(vals)] = np.max(abs(vals), axis=1)
                sm += (vals * vals).sum(0)
            halfwidth = np.sort(dev)[1899]
            mats[h + "Band"] = np.array([halfwidth])
            mats[h + "RMSE"] = np.sqrt(sm / B).reshape(orig.shape)
        np.savez(Z / f"gam_boot_{k}.npz", beta=bh, age=t, **mats)
        return pd.concat(rows)

    csvout(O / "gam_regions.csv", pd.concat([run(k, wt, y) for k in order]))
    t = np.load(Z / "gam_boot_0.npz")["age"]

    def loc(x):
        return np.flatnonzero(np.isclose(t, x, rtol=0, atol=1e-8)).item()

    def mat(k, kind):
        return np.fromfile(Z / (kind + str(k + 1) + ".bin"), "<f8").reshape(len(t), 98, -1)

    def coefs(k):
        with np.load(Z / f"gam_boot_{k}.npz") as obj:
            assert np.array_equal(obj["age"], t) and obj["beta"].shape == (2000, 100)
            return obj["beta"]

    def regional(k, kind):
        M = mat(k, kind)
        design = np.einsum("rd,adk->ark", mix, M, optimize=True)
        return (coefs(k) @ design.reshape(-1, M.shape[2]).T).reshape(B + 1, len(t), 6)

    def write(n, data):
        csvout(O / (n + ".csv"), data)

    def critical(v):
        return np.sort(v, axis=0)[1899]

    def pval(mx, stat):
        return (2000 - np.searchsorted(np.sort(mx), abs(stat), side="left")) / 2000

    def std(v):
        se = v[1:].std(axis=0, ddof=1)
        assert np.isfinite(se).all() and se.min() > 0
        return se, (v[1:] - v[0]) / se

    def intervals(v):
        return np.quantile(v[1:], [0.025, 0.975], axis=0)

    def bound(v):
        return np.max(np.abs(v.reshape(B, -1)), axis=1)

    def stages(y):
        return np.stack([(y[:, loc(h)] - y[:, loc(l)]) / (h - l) for l, h in windows], axis=1)

    def stats(v):
        se, u = std(v)
        m = bound(u)
        a = pd.DataFrame(
            {
                "Estimate": v[0].ravel(),
                "SE": se.ravel(),
                "PointP": ((1 + (abs(u) >= abs(v[0] / se)).sum(0)) / 2000).ravel(),
            }
        )
        return a, m

    def collect(k):
        full = mat(k, "gradient")
        b = coefs(k)
        chunk = []
        mx = np.zeros(B)
        for start in range(0, len(t), 18):
            m = full[start : start + 18]
            y = b @ m.reshape(-1, 100).T
            x, part = stats(y)
            mx = np.maximum(mx, part)
            chunk.append(x)
        surf = pd.concat(chunk, ignore_index=True)
        surf.insert(0, "Age", np.repeat(t, 98))
        surf.insert(1, "Depth", np.tile(depth, len(t)))
        u = regional(k, "gradient")
        v = regional(k, "grid")
        old = pd.read_csv(O / f"A_{names[k]}.csv")
        np.testing.assert_allclose(old.Derivative, surf.Estimate, atol=1e-8)
        np.testing.assert_allclose(
            u[0], surf.Estimate.to_numpy().reshape(-1, 98) @ mix.T, atol=1e-8
        )
        np.testing.assert_allclose(v[0], old.Estimate.to_numpy().reshape(-1, 98) @ mix.T, atol=1e-8)
        reg, rm = stats(u)
        reg.insert(0, "Age", np.repeat(t, 6))
        reg.insert(1, "Region", np.tile(regions, len(t)))
        reg["Level"] = v[0].ravel()
        av = stages(v)
        stage, sm = stats(av)
        stage.insert(0, "From", np.repeat([a for a, b in windows], 6))
        stage.insert(1, "To", np.repeat([b for a, b in windows], 6))
        stage.insert(2, "Region", np.tile(regions, len(windows)))
        stage["NetDifference"] = stage.Estimate * (stage.To - stage.From)
        for df, vals in [(stage, av), (reg, u)]:
            lo, hi = intervals(vals)
            df["PointLo"] = lo.ravel()
            df["PointHi"] = hi.ravel()
        result = []
        for typ, df, m in [("depth", surf, mx), ("regions", reg, rm), ("periods", stage, sm)]:
            df.insert(0, "Metric", names[k])
            df["MetricLo"] = df.Estimate - critical(m) * df.SE
            df["MetricHi"] = df.Estimate + critical(m) * df.SE
            df["MetricP"] = pval(m, df.Estimate / df.SE)
            result.append((typ, df, m))
        return result

    def contrasts():
        data = {}
        maxima = {}
        for k in order:
            for name, df, m in collect(k):
                data.setdefault(name, []).append(df)
                maxima.setdefault(name, []).append(m)
        limits = []
        for name, dfs in data.items():
            reps = np.vstack(maxima[name])
            full = reps.max(0)
            for met, m in zip([names[k] for k in order] + ["All"], [*reps, full]):
                limits.append({"Family": name, "Metric": met, "Critical": critical(m)})
            df = pd.concat(dfs, ignore_index=True)
            df["SimLo"] = df.Estimate - critical(full) * df.SE
            df["SimHi"] = df.Estimate + critical(full) * df.SE
            df["AdjustedP"] = pval(full, df.Estimate / df.SE)
            df["Sign"] = (df.SimLo > 0).astype(int) - (df.SimHi < 0).astype(int)
            write(name, df)
            if name == "periods":
                print(
                    df[(df.Region == "InnerMinusOuter")]
                    .pivot(index="Metric", columns="From", values="AdjustedP")
                    .round(4)
                )
                continue
        write("critical", limits)

    contrasts()


def structural(z, draws, out):
    Z = out / "work" / "structural"
    O = out / "structural"
    a = z["age"]
    y = z["structure"]
    d = depth

    def output(name, data):
        csvout(O / (name + ".csv"), data)

    def binary(name):
        return np.fromfile(Z / (name + "1.bin"), dtype="<f8")

    def gam():
        rho, *beta = binary("coef")
        beta = np.array(beta)
        p = len(beta)
        train = binary("train").reshape(len(a), 98, p)
        xx = train - (98 / (98 + rho)) * train.mean(1, keepdims=True)
        mat = train.transpose(0, 2, 1) @ xx
        rhs = np.einsum("ndk,nd->nk", xx, y)
        pen = binary("penalty").reshape(p, p)
        wt = np.array([np.bincount(j, minlength=877) for j in draws], float)
        co = np.linalg.solve(
            (wt @ mat.reshape(len(a), -1)).reshape(-1, p, p) + pen, (wt @ rhs)[:, :, None]
        )[:, :, 0]
        assert np.isfinite(co).all()
        np.testing.assert_allclose(co[0], beta, rtol=2e-6, atol=1e-7)
        ref = pd.read_csv(O / "A_t1t2.csv")
        tt = ref.Age.unique()
        G = binary("grid").reshape(len(tt), 98, p)
        W = weights(d)
        summary = []
        surfs = []
        collection = {"age": tt, "coef": co}
        for tag, design in [("Estimate", G), ("Derivative", binary("gradient").reshape(G.shape))]:
            pred = design @ co[0]
            err = abs(pred - ref[tag].values.reshape(pred.shape)).max()
            assert err < 1e-7
            print(tag, "max discrepancy", err)
            region = (co @ (W @ design).reshape(-1, p).T).reshape(len(co), len(tt), 5)
            collection[tag] = region
            mn = region[0]
            se = region[1:].std(0, ddof=1)
            critical = np.sort(np.max(abs((region[1:] - mn) / se), (1, 2)))[1899]
            qlo, qhi = np.quantile(region[1:], [0.025, 0.975], axis=0)
            for i, label in enumerate(["All", "Inner", "Middle", "Outer", "Gap"]):
                v = mn[:, i]
                sl = v - critical * se[:, i]
                sh = v + critical * se[:, i]
                transform = (lambda z: 100 * np.expm1(z)) if i == 4 else np.exp
                if tag == "Derivative":
                    transform = lambda z: z
                summary.append(
                    pd.DataFrame(
                        {
                            "Variable": tag,
                            "Region": label,
                            "Age": tt,
                            "LogEstimate": v,
                            "Estimate": transform(v),
                            "PointLo": transform(qlo[:, i]),
                            "PointHi": transform(qhi[:, i]),
                            "SimLo": transform(sl),
                            "SimHi": transform(sh),
                        }
                    )
                )
            dev = np.empty(1999)
            op = design.reshape(-1, p).T
            for j in range(0, 1999, 100):
                m = (co[j + 1 : j + 101] - co[0]) @ op
                dev[j : j + len(m)] = np.max(abs(m), axis=1)
            half = np.sort(dev)[1899]
            surfs.append(
                pd.DataFrame(
                    {
                        "Variable": tag,
                        "Age": tt.repeat(98),
                        "Depth": np.tile(d, len(tt)),
                        "LogScale": pred.ravel(),
                        "Lo": pred.ravel() - half,
                        "Hi": pred.ravel() + half,
                    }
                )
            )
        output("gam_regions", pd.concat(summary))
        output("gam_surface", pd.concat(surfs))
        np.savez(Z / "gamm.npz", **collection)
        periods = [(10, 20), (24, 34), (40, 60), (60, 80), (80, 89), (40, 80)]
        m = collection["Estimate"]
        # Joint conditional simultaneous intervals across all 30 displayed contrasts.
        ix = lambda t: np.where(tt == t)[0].item()
        vals = []
        for l, h in periods:
            change = 100 * np.expm1(m[:, ix(h)] - m[:, ix(l)])
            change[:, 4] = 100 * (np.exp(m[:, ix(h), 4]) - np.exp(m[:, ix(l), 4]))
            vals.append(change)
        v = np.stack(vals, axis=1)
        se = v[1:].std(0, ddof=1)
        dev = abs((v[1:] - v[0]) / se).max((1, 2))
        crit = np.sort(dev)[1899]
        rows = []
        for j, (l, h) in enumerate(periods):
            for i, label in enumerate(["All", "Inner", "Middle", "Outer", "Gap"]):
                q = v[0, j, i]
                w = crit * se[j, i]
                rows.append(
                    {
                        "From": l,
                        "To": h,
                        "Region": label,
                        "Change": q,
                        "Units": "pp" if i == 4 else "percent",
                        "Lo": q - w,
                        "Hi": q + w,
                        "P": (1 + sum(dev >= abs(q) / se[j, i])) / 2000,
                    }
                )
        output("contrasts", rows)
        curves = []
        for code in ["A"] + groups:
            t = pd.read_csv(O / (code + "_t1t2.csv"))
            u = t.Estimate.values.reshape(-1, 98) @ W.T
            curves.append(
                pd.DataFrame(
                    {
                        "Model": code,
                        "Age": t.Age.unique(),
                        "All": np.exp(u[:, 0]),
                        "Inner": np.exp(u[:, 1]),
                        "Middle": np.exp(u[:, 2]),
                        "Outer": np.exp(u[:, 3]),
                        "Gap": 100 * np.expm1(u[:, 4]),
                    }
                )
            )
        output("cohort_regions", pd.concat(curves))
        print(pd.DataFrame(rows).query("Region=='Gap'").round(4).to_string(index=False))

    gam()
