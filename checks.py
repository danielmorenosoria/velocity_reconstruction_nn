import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

import velrecon as vr
from run_boxes import BOXES, OUT, SHIFTS, constant_width, features, recalibration


class TwoWidthMLP(vr.PosteriorMLP):
    def __init__(self, d_in, h=128):
        super().__init__(d_in, "gauss", h)
        self.extra = nn.Linear(h, 1)
        self.logit = nn.Linear(h, 1)

    def forward(self, x):
        h = self.body(x)
        narrow = self.log_scale(h).clamp(-4, 4).squeeze(-1)
        wide = narrow + nn.functional.softplus(self.extra(h)).squeeze(-1)
        return self.mu(h).squeeze(-1), narrow, wide, self.logit(h).squeeze(-1)


def two_width_nll(y, mu, narrow, wide, logit):
    def logp(ls):
        return -0.5 * ((y - mu) / ls.exp()) ** 2 - ls - 0.5 * float(np.log(2 * np.pi))

    log_w = nn.functional.logsigmoid
    return -torch.logaddexp(log_w(-logit) + logp(narrow), log_w(logit) + logp(wide)).mean()


def two_width_loglike(train, test, seed):
    torch.manual_seed(seed)
    X, y = train["X"], train["v"]
    xm, xs, ym, ys = X.mean(0), X.std(0) + 1e-8, float(y.mean()), float(y.std())
    Xt, yt = torch.tensor((X - xm) / xs), torch.tensor((y - ym) / ys)
    net = TwoWidthMLP(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=vr.LR)
    for _ in range(vr.EPOCHS):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), vr.BATCH):
            b = perm[i : i + vr.BATCH]
            opt.zero_grad()
            two_width_nll(yt[b], *net(Xt[b])).backward()
            opt.step()
    with torch.no_grad():
        out = net(torch.tensor((test["X"] - xm) / xs))
    return float(-two_width_nll(torch.tensor((test["v"] - ym) / ys), *out) - np.log(ys))


def scores(y, mu, scale, nu, r_nn):
    c = vr.calibration(y, mu, scale, nu, r_nn, y.std())
    pit = stats.t.cdf((y - mu) / scale, df=nu)
    c["cov99"] = float(((pit >= 0.005) & (pit <= 0.995)).mean())
    c |= {f"cond68_{q + 1}": x for q, x in enumerate(c.pop("cond68"))}
    return {k: c[k] for k in ["loglike", "cov68", "cov90", "cov99", "ece", *(f"cond68_{q}" for q in range(1, 6))]}


def residual_nu(r):
    return vr.fit_student(r / r.std())[0]


def shape(hod, i):
    train, test, calib = (features(BOXES[(i + j) % len(BOXES)], hod) for j in range(3))
    y, sat = test["v"].astype(float), test["is_sat"]
    rows, tails = [], {}
    for head, name in [("gauss", "Gaussian"), ("student", "Student-t")]:
        model = vr.VelocityPosterior(head, seed=i).fit(train["X"], train["v"])
        mu, scale, nu = (a.astype(float) for a in model.predict(test["X"]))
        recal = recalibration(model, calib, "v", test["r_nn"])
        for label, s in [(name, scale), (f"{name}, recalibrated", scale * recal)]:
            rows.append(dict(hod=hod, pair=i, model=label, r=vr.corr(mu, y)) | scores(y, mu, s, nu, test["r_nn"]))
        tails[f"{name} network"] = residual_nu(y - mu)
        if head == "gauss":
            tails["Gaussian network, scaled by its width"] = residual_nu((y - mu) / scale)
    rows.append(dict(hod=hod, pair=i, model="two-width Gaussian", loglike=two_width_loglike(train, test, i)))

    resid = y - mu
    v_tr, v_te = train["X"][:, 2].astype(float), test["X"][:, 2].astype(float)
    tails["linear theory"] = residual_nu(y - v_te)
    tails["linear theory, rescaled"] = residual_nu(y - v_te * (v_tr @ train["v"]) / (v_tr @ v_tr))
    model = vr.VelocityPosterior(seed=i).fit(train["X"][:, :3], train["v"])
    tails["linear velocities only"] = residual_nu(y - model.predict(test["X"][:, :3])[0])
    tails["centrals"], tails["satellites"] = residual_nu(resid[~sat]), residual_nu(resid[sat])
    tails["halo velocity"] = residual_nu(test["v_host"].astype(float))
    f, a, b = sat.mean(), resid[~sat].var(), resid[sat].var()
    mixture = 3 * ((1 - f) * a**2 + f * b**2) / ((1 - f) * a + f * b) ** 2 - 3
    tails = dict(hod=hod, pair=i) | tails | {"two-population kurtosis share": mixture / stats.kurtosis(resid)}
    return rows, [tails]


def shift(i):
    train, calib = features(BOXES[i], "fiducial"), features(BOXES[i + 2], "fiducial")
    model = vr.VelocityPosterior(seed=i).fit(train["X"], train["v"])
    width, nu0 = constant_width((train["v"] - model.predict(train["X"])[0]).astype(float))
    rows = []
    for name in ["fiducial", "logM1=13.4", "logM1=14.6", *SHIFTS, "molino"]:
        test = features(BOXES[i + 1], name)
        y, n = test["v"].astype(float), len(test["v"])
        mu, scale, nu = (a.astype(float) for a in model.predict(test["X"]))
        scale = scale * recalibration(model, calib, "v", test["r_nn"])
        for label, s, d in [("per-galaxy t, recalibrated", scale, nu),
                            ("constant-width t", np.full(n, width), np.full(n, nu0))]:
            rows.append(dict(test_hod=name, pair=i, model=label) | scores(y, mu, s, d, test["r_nn"]))
    return rows


if __name__ == "__main__":
    jobs = sys.argv[1:] or ["shape", "shift"]
    folder = OUT / "checks"
    folder.mkdir(parents=True, exist_ok=True)
    if "shape" in jobs:
        parts = [shape(hod, i) for hod in ("fiducial", "molino") for i in range(len(BOXES))]
        pd.DataFrame([r for p in parts for r in p[0]]).to_csv(folder / "shape.csv", index=False)
        pd.DataFrame([r for p in parts for r in p[1]]).to_csv(folder / "tails.csv", index=False)
    if "shift" in jobs:
        pd.DataFrame([r for i in range(5) for r in shift(i)]).to_csv(folder / "shift.csv", index=False)
