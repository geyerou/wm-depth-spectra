"""Run the main models or the separate candidate-peak and reliability summaries."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from spectra import names
from threadpoolctl import threadpool_limits

groups = ["HCPD", "HCPY", "HCPA"]
depth = np.arange(2, 100) * 0.01 + 0.005
B = 1999


def profiles(manifest, peak=False):
    data = pd.read_csv(manifest)
    paths = [(manifest.parent / p).resolve() for p in data.profile]
    g = np.array([groups.index(c) for c in data.cohort])
    expected = [177, 168, 533 if peak else 532]
    if np.bincount(g).tolist() != expected or len(paths) != len(set(paths)):
        raise ValueError(f"Expected distinct participant profiles in cohort counts {expected}")
    fields = (
        ["rates", "pooled", "measures", "counts", "contrasts"]
        if peak
        else ["y", "structure", "adjustment", "bin01", "flag10", "restricted", "spectra"]
    )
    arrays = {k: [] for k in fields}
    for p, c in zip(paths, g):
        with np.load(p, allow_pickle=False) as f:
            assert list(f["features"]) == names and np.isclose(f["tr"], 0.72 if c == 1 else 0.8)
            for key in fields:
                arrays[key].append(f[key])
    z = {k: np.stack(v) for k, v in arrays.items()}
    z["g"] = g
    if peak:
        return z
    z["age"] = data.age.to_numpy(float)
    z["sex"] = data.sex.to_numpy(float)
    z["fd"] = data[["fd1", "fd2", "fd3", "fd4"]].to_numpy(float)
    assert z["y"].shape == (877, 2, 4, 98, 7) and z["structure"].shape == (877, 98)
    assert z["adjustment"].shape == (877, 98, 4) and z["bin01"].shape == (877, 4, 7)
    assert z["restricted"].shape == (877, 98, 12)
    assert z["spectra"].shape == (877, 9, 169)
    assert all(np.isfinite(v).all() for v in z.values())
    assert np.isin(z["sex"], [0, 1]).all() and (z["fd"] >= 0).all()
    assert z["age"].min() >= 8 and z["age"].max() <= 90 and (~z["flag10"]).any(1).all()
    return z


def group_spectra(z, out):
    from spectra import fm, fw

    avg = z["spectra"].mean(0)
    rows = []
    for name, obs, freq in [
        ("Multitaper", avg[:, :72], fm),
        ("Welch", avg[:, 72:108], fw),
        ("LogMultitaper", avg[:, 108:], fm[11:]),
    ]:
        for label, values in zip(
            ["Inner", "Middle", "Outer"] + [f"L{i}" for i in range(1, 7)], obs
        ):
            rows.append(pd.DataFrame({"Method": name, "Region": label, "Hz": freq, "Mean": values}))
    pd.concat(rows).to_csv(out / "spectra.csv", index=False)


def resample(g):
    rng = np.random.default_rng(2026121605)
    strata = [np.where(g == i)[0] for i in np.unique(g)]
    return np.vstack(
        [np.arange(len(g))]
        + [np.concatenate([rng.choice(k, len(k)) for k in strata]) for _ in range(B)]
    ).astype("i4")


def design(z, work):
    age, sex, g = z["age"], z["sex"], z["g"]
    fd = z["fd"].mean(1)
    people = pd.DataFrame(
        {"pid": np.arange(1, len(g) + 1), "age": age, "co": np.array(groups)[g], "sx": sex - 0.5}
    )
    scans = people.loc[people.index.repeat(4)].copy()
    scans["fb"] = ((fd - 0.16) / 0.1).repeat(4)
    scans["fw"] = ((z["fd"] - fd[:, None]) / 0.1).ravel()
    scans["ss"] = np.tile([-0.5, -0.5, 0.5, 0.5], len(g))
    scans["pe"] = np.tile([-0.5, 0.5, -0.5, 0.5], len(g))
    for name, frame, y in [
        ("functional", scans, z["y"][:, 0].transpose(3, 0, 1, 2)),
        ("structural", people, z["structure"]),
    ]:
        folder = work / name
        folder.mkdir()
        frame.to_csv(folder / "design.csv", index=False)
        y.astype("<f8").tofile(folder / "y.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--peaks",
        action="store_true",
        help="Use the earlier sample for peak and ICC summaries only",
    )
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Python assertions must be enabled")
    if args.out.exists():
        parser.error("Choose a new output directory")
    z = profiles(args.manifest, args.peaks)
    args.out.mkdir(parents=True)
    if args.peaks:
        from repeatability import summarise

        summarise(z, args.out)
        return
    from associations import associations
    from interaction import tests
    from intervals import functional, structural
    from moderation import moderation

    work = args.out / "work"
    work.mkdir()
    draws = resample(z["g"])
    group_spectra(z, args.out)
    design(z, work)
    tests(z, draws, args.out)
    subprocess.run(
        [
            args.rscript,
            "--vanilla",
            str(Path(__file__).with_name("curves.R")),
            str(args.out.resolve()),
        ],
        check=True,
    )
    functional(z, draws, args.out)
    structural(z, draws, args.out)
    associations(z, draws, args.out)
    moderation(z, draws, args.out)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
