import sys
from pathlib import Path

import numpy as np
import pandas as pd

import velrecon as vr

BOXES = sorted(Path("data/fiducial").iterdir(), key=lambda p: int(p.name))[:10]
OUT = Path("results")
HODS = {"fiducial": vr.FIDUCIAL_HOD, "molino": vr.MOLINO_HOD}
HODS |= {f"logM1={m}": dict(vr.FIDUCIAL_HOD, logM1=m) for m in (13.4, 13.7, 14.3, 14.6)}
SHIFTS = {
    "velbias mild": dict(alpha_c=0.3, alpha_s=1.6),
    "velbias strong": dict(alpha_c=0.6, alpha_s=2.2),
    "assembly mild": dict(a_bias=0.3),
    "assembly strong": dict(a_bias=0.6),
}
HODS |= {name: dict(vr.FIDUCIAL_HOD, **change) for name, change in SHIFTS.items()}


def features(box, hod):
    path = Path("cache") / f"{hod}_{box.name}.npz"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        gal = vr.mock_galaxies(box, HODS[hod])
        X, n5, r_nn = vr.build_features(gal)
        np.savez(path, X=X, n5=n5, r_nn=r_nn, **{k: gal[k] for k in ("v", "v_host", "is_sat", "bias")})
    return dict(np.load(path))


def constant_width(resid):
    nu, s = vr.fit_student(resid / resid.std())
    return s * float(resid.std()), nu


def binned_width(resid, r_nn, r_test, n=10):
    edges = np.quantile(r_nn, np.linspace(0, 1, n + 1)[1:-1])
    fits = np.array([constant_width(resid[np.digitize(r_nn, edges) == i]) for i in range(n)])
    return fits[np.digitize(r_test, edges)].T


def recalibration(model, calib, target, r_test, n=10):
    mu, scale, nu = (a.astype(float) for a in model.predict(calib["X"]))
    ratio = np.abs(calib[target] - mu) / vr.half_width(scale, nu)
    edges = np.quantile(calib["r_nn"], np.linspace(0, 1, n + 1)[1:-1])
    which = np.digitize(calib["r_nn"], edges)
    return np.array([np.quantile(ratio[which == i], 0.68) for i in range(n)])[np.digitize(r_test, edges)]


def ksz_amplitude(v_hat, v_host, n5, coupling):
    delta = (n5 - n5.mean()) / n5.std()
    tau = np.clip(1 + coupling * delta, 0.1, None)
    return float(np.sum(tau * v_host * v_hat) / np.sum(v_hat**2) / tau.mean())


def run(hod, target, i):
    train, test, calib = (features(BOXES[(i + j) % len(BOXES)], hod) for j in range(3))
    y_tr, y = train[target].astype(float), test[target].astype(float)
    model = vr.VelocityPosterior(seed=i).fit(train["X"], train[target])
    mu_tr = model.predict(train["X"])[0]
    mu, scale, nu = (a.astype(float) for a in model.predict(test["X"]))
    resid = y_tr - mu_tr
    widths = {
        "per-galaxy t": (scale, nu),
        "per-galaxy t, recalibrated": (scale * recalibration(model, calib, target, test["r_nn"]), nu),
        "density-binned t": binned_width(resid, train["r_nn"], test["r_nn"]),
        "constant-width t": [np.full(len(y), a) for a in constant_width(resid)],
    }
    v_lin = test["X"][:, 2].astype(float)
    nu_res, _ = vr.fit_student((y - mu) / (y - mu).std())
    shared = dict(
        hod=hod, target=target, train=BOXES[i].name, test=BOXES[(i + 1) % len(BOXES)].name, n=len(y),
        f_sat=test["is_sat"].mean(), bias=float(test["bias"]), r=vr.corr(mu, y), r_linear=vr.corr(v_lin, y),
        nu_residual=nu_res, **{f"ksz_{c}": ksz_amplitude(mu, test["v_host"], test["n5"], c) for c in (0.0, 0.5, 1.0)},
        ksz_linear=ksz_amplitude(v_lin, test["v_host"], test["n5"], 0.0),
    )
    rows = []
    for name, (s, n) in widths.items():
        c = vr.calibration(y, mu, s, n, test["r_nn"], y_tr.std())
        c |= {f"cond68_{q + 1}": x for q, x in enumerate(c.pop("cond68"))}
        c.pop("reliability")
        rows.append(shared | dict(model=name) | c)
    if hod == "fiducial" and i == 0:
        width = widths["per-galaxy t, recalibrated"][0]
        np.savez_compressed(Path("cache") / f"example_{target}.npz", y=y, mu=mu, scale=width, nu=nu, is_sat=test["is_sat"])
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for job in sys.argv[1:] or [f"{h}:v" for h in HODS if h not in SHIFTS] + ["fiducial:v_host", "molino:v_host"]:
        hod, target = job.split(":")
        rows = [r for i in range(len(BOXES)) for r in run(hod, target, i)]
        pd.DataFrame(rows).to_csv(OUT / f"{hod}_{target}.csv", index=False)
