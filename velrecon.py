from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy import optimize, stats
from scipy.spatial import cKDTree
from scipy.special import erf

BOX = 1000.0  # Mpc/h
Z = 0.5
OM = 0.3175
RHO_M = OM * 2.775e11
G_NEWTON = 4.301e-9  # Mpc (km/s)^2 / Msun
GRID = 256
RSMOOTH = 10.0  # Mpc/h
K_NN = 10
EPOCHS, BATCH, LR = 80, 4096, 2e-3
QGRID = np.linspace(0.05, 0.95, 19)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FIDUCIAL_HOD = dict(
    logMmin=13.0, sigma_logM=0.2, logM0=13.0, logM1=14.0, alpha=1.0,
    alpha_c=0.0, alpha_s=1.0, conc=5.0,
)
# Molino mocks, Hahn & Villaescusa-Navarro (arXiv:2012.02200)
MOLINO_HOD = dict(FIDUCIAL_HOD, logMmin=13.65, logM0=14.0, alpha=1.1)


def growth():
    ez2 = OM * (1 + Z) ** 3 + (1 - OM)
    f = (OM * (1 + Z) ** 3 / ez2) ** 0.55
    aH = 100.0 * np.sqrt(ez2) / (1 + Z)
    return f, aH


def load_halos(box_dir, snap=3):
    # Gadget FoF group_tab layout, as in Pylians readfof
    path = Path(box_dir) / f"groups_{snap:03d}" / f"group_tab_{snap:03d}.0"
    with open(path, "rb") as f:
        n = np.fromfile(f, np.int32, 1)[0]
        np.fromfile(f, np.int32, 2)
        np.fromfile(f, np.uint64, 1)
        if np.fromfile(f, np.uint32, 1)[0] != 1:
            raise ValueError("expected a single-file FoF catalogue")
        np.fromfile(f, np.int32, 2 * n)
        mass = np.fromfile(f, np.float32, n)
        pos = np.fromfile(f, np.float32, 3 * n).reshape(n, 3)
        vel = np.fromfile(f, np.float32, 3 * n).reshape(n, 3)
    return pos / 1e3, vel * (1 + Z), mass * 1e10


def nfw_radii(n, rvir, c, rng):
    m = lambda x: np.log(1 + x) - x / (1 + x)
    x = np.geomspace(1e-3, c, 200)
    return np.interp(rng.random(n) * m(c), m(x), x) / c * rvir


def populate(hpos, hvel, hmass, hod, seed=0):
    rng = np.random.default_rng(seed)
    lm = np.log10(hmass)
    ncen = 0.5 * (1 + erf((lm - hod["logMmin"]) / (np.sqrt(2) * hod["sigma_logM"])))
    if hod.get("a_bias"):
        p = hpos % BOX
        env = cKDTree(p, boxsize=BOX).query_ball_point(p, r=10.0, return_length=True).astype(float)
        ncen = np.clip(ncen * (1 + hod["a_bias"] * (env - env.mean()) / env.std()), 0, 1)
    has = rng.random(len(lm)) < ncen
    base = np.clip(10**lm - 10 ** hod["logM0"], 0, None)
    lam = np.where(lm > hod["logM0"], (base / 10 ** hod["logM1"]) ** hod["alpha"], 0.0)
    nsat = rng.poisson(np.clip(lam, 0, None)) * has

    rvir = (3 * hmass / (800 * np.pi * RHO_M)) ** (1 / 3)
    svir = np.sqrt(G_NEWTON * hmass * (1 + Z) / (2 * rvir))

    cvel = hvel[has].copy()
    cvel[:, 2] += hod["alpha_c"] * svir[has] * rng.normal(0, 1, has.sum())
    host = np.repeat(np.arange(len(hmass)), nsat)
    d = rng.normal(0, 1, (len(host), 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = nfw_radii(len(host), 1.0, hod["conc"], rng) * rvir[host]
    spos = hpos[host] + d * r[:, None]
    svel = hvel[host] + hod["alpha_s"] * svir[host, None] * rng.normal(0, 1, (len(host), 3))
    return dict(
        pos=np.concatenate([hpos[has], spos]) % BOX,
        vel=np.concatenate([cvel, svel]),
        host_vel=np.concatenate([hvel[has], hvel[host]]),
        is_sat=np.repeat([False, True], [has.sum(), len(host)]),
    )


def cic_overdensity(pos, g=GRID):
    d = np.zeros((g, g, g))
    x = pos / BOX * g
    i0 = np.floor(x).astype(int)
    w1 = x - i0
    w0 = 1.0 - w1
    i0 %= g
    i1 = (i0 + 1) % g
    for corner in np.ndindex(2, 2, 2):
        idx = tuple((i1 if c else i0)[:, a] for a, c in enumerate(corner))
        w = [(w1 if c else w0)[:, a] for a, c in enumerate(corner)]
        np.add.at(d, idx, w[0] * w[1] * w[2])
    return d / d.mean() - 1.0


def wavevectors():
    kf = 2 * np.pi * np.fft.fftfreq(GRID, d=BOX / GRID)
    kz = 2 * np.pi * np.fft.rfftfreq(GRID, d=BOX / GRID)
    return np.meshgrid(kf, kf, kz, indexing="ij")


def linear_power(k, h=0.6711, ob=0.049, ns=0.9624, sigma8=0.834):
    # Eisenstein & Hu (1998) no-wiggle transfer function, scaled to z = 0.5
    om, theta = OM * h**2, 2.7255 / 2.7
    s = 44.5 * np.log(9.83 / om) / np.sqrt(1 + 10 * (ob * h**2) ** 0.75)
    fb = ob / OM
    a = 1 - 0.328 * np.log(431 * om) * fb + 0.38 * np.log(22.3 * om) * fb**2

    def shape(k):
        gamma = OM * h * (a + (1 - a) / (1 + (0.43 * k * h * s) ** 4))
        q = k * theta**2 / gamma
        L = np.log(2 * np.e + 1.8 * q)
        return k**ns * (L / (L + (14.2 + 731 / (1 + 62.5 * q)) * q**2)) ** 2

    kk = np.geomspace(1e-4, 50, 4000)
    x = 8 * kk
    w = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    norm = sigma8**2 / np.trapezoid(kk**3 * shape(kk) * w**2 / (2 * np.pi**2), np.log(kk))

    def growth_factor(z):
        omz = OM * (1 + z) ** 3 / (OM * (1 + z) ** 3 + 1 - OM)
        return 2.5 * omz / (omz ** (4 / 7) - (1 - omz) + (1 + omz / 2) * (1 + (1 - omz) / 70)) / (1 + z)

    return norm * (growth_factor(Z) / growth_factor(0)) ** 2 * shape(k)


def linear_bias(pos, kmax=0.08):
    dk = np.fft.rfftn(cic_overdensity(pos))
    k = np.sqrt(sum(ki**2 for ki in wavevectors()))
    use = (k > 0) & (k < kmax)
    use[:, :, 0] = False
    power = np.abs(dk[use]) ** 2 * BOX**3 / GRID**6 - BOX**3 / len(pos)
    return float(np.sqrt(power.sum() / linear_power(k[use]).sum()))


def linear_velocity(pos, bias):
    f, aH = growth()
    dk = np.fft.rfftn(cic_overdensity(pos))
    k = wavevectors()
    k2 = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
    k2[0, 0, 0] = 1.0
    mu2 = k[2] ** 2 / k2
    kernel = 1j * aH * f / k2 / (bias + f * mu2) * np.exp(-0.5 * k2 * RSMOOTH**2)
    cell = tuple(((pos / BOX * GRID).astype(int) % GRID).T)
    return np.column_stack(
        [np.fft.irfftn(kernel * ka * dk, s=(GRID,) * 3, axes=(0, 1, 2))[cell] for ka in k]
    )


def mock_galaxies(box_dir, hod=FIDUCIAL_HOD, bias=None, seed=1):
    g = populate(*load_halos(box_dir), hod, seed)
    pos, v = g["pos"], g["vel"][:, 2]
    bias = linear_bias(pos) if bias is None else bias
    s = pos.copy()
    s[:, 2] = (pos[:, 2] + v / growth()[1]) % BOX
    return dict(pos=s, vlin=linear_velocity(s, bias), v=v.astype(np.float32),
                v_host=g["host_vel"][:, 2].astype(np.float32), is_sat=g["is_sat"], bias=bias)


def build_features(gal):
    pos, vlin = gal["pos"], gal["vlin"]
    tree = cKDTree(pos, boxsize=BOX)
    n5 = tree.query_ball_point(pos, r=5.0, return_length=True, workers=-1).astype(float)
    n15 = tree.query_ball_point(pos, r=15.0, return_length=True, workers=-1).astype(float)
    dist, idx = tree.query(pos, k=K_NN + 1, workers=-1)
    idx = idx[:, 1:]
    rel = pos[idx] - pos[:, None, :]
    rel -= BOX * np.round(rel / BOX)
    los = np.abs(rel[:, :, 2]).std(1)
    perp = np.hypot(rel[:, :, 0], rel[:, :, 1]).std(1)
    vz = vlin[:, 2]
    X = np.column_stack(
        [vlin, vz[idx].mean(1), vz[idx].std(1), los / (perp + 1e-6), los, perp, np.log1p(n5), np.log1p(n15)]
    )
    return X.astype(np.float32), n5.astype(np.float32), dist[:, -1]


class PosteriorMLP(nn.Module):
    def __init__(self, d_in, head, h=128):
        super().__init__()
        self.head = head
        self.body = nn.Sequential(nn.Linear(d_in, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU())
        self.mu = nn.Linear(h, 1)
        self.log_scale = nn.Linear(h, 1)
        if head == "student":
            self.log_nu = nn.Linear(h, 1)

    def forward(self, x):
        h = self.body(x)
        mu = self.mu(h).squeeze(-1)
        ls = self.log_scale(h).clamp(-4, 4).squeeze(-1)
        if self.head == "gauss":
            return mu, ls
        return mu, ls, self.log_nu(h).clamp(-2, 4).squeeze(-1)


def gauss_nll(y, mu, ls):
    return (0.5 * ((y - mu) / ls.exp()) ** 2 + ls).mean()


def student_nll(y, mu, ls, log_nu):
    nu = 2.0 + log_nu.exp()
    z = (y - mu) / ls.exp()
    logp = (
        torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * float(np.pi)) - ls
        - (nu + 1) / 2 * torch.log1p(z**2 / nu)
    )
    return -logp.mean()


class VelocityPosterior:
    def __init__(self, head="student", seed=0, epochs=EPOCHS):
        self.head, self.seed, self.epochs = head, seed, epochs

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-8
        self.ym, self.ys = float(y.mean()), float(y.std())
        Xt = torch.tensor((X - self.xm) / self.xs).to(DEVICE)
        yt = torch.tensor((y - self.ym) / self.ys).to(DEVICE)
        self.net = PosteriorMLP(X.shape[1], self.head).to(DEVICE)
        loss = student_nll if self.head == "student" else gauss_nll
        opt = torch.optim.Adam(self.net.parameters(), lr=LR)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt)).to(DEVICE)
            for i in range(0, len(Xt), BATCH):
                b = perm[i : i + BATCH]
                opt.zero_grad()
                loss(yt[b], *self.net(Xt[b])).backward()
                opt.step()
        return self

    @torch.no_grad()
    def predict(self, X):
        Xt = torch.tensor((X - self.xm) / self.xs, dtype=torch.float32).to(DEVICE)
        mu, ls, *rest = (t.cpu().numpy() for t in self.net(Xt))
        nu = 2.0 + np.exp(rest[0]) if rest else np.full(len(X), np.inf)
        return mu * self.ys + self.ym, np.exp(ls) * self.ys, nu


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def quintiles(x):
    rank = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return (rank * 5 // len(x)).clip(0, 4)


def half_width(scale, nu):
    return scale * stats.t.ppf(0.84, df=nu)


def calibration(y, mu, scale, nu, r_nn, prior_std):
    pit = stats.t.cdf((y - mu) / scale, df=nu)
    in68 = (pit >= 0.16) & (pit <= 0.84)
    hw = half_width(scale, nu)
    q = quintiles(-r_nn)
    return dict(
        loglike=float(stats.t.logpdf(y, df=nu, loc=mu, scale=scale).mean()),
        cov68=float(in68.mean()),
        cov90=float(((pit >= 0.05) & (pit <= 0.95)).mean()),
        ece=float(np.mean([abs((pit <= p).mean() - p) for p in QGRID])),
        sharpness=float(hw.mean() / prior_std),
        nu=float(np.median(nu)),
        cond68=[float(in68[q == i].mean()) for i in range(5)],
        reliability=[float((pit <= p).mean()) for p in QGRID],
    )


def fit_student(z):
    def nll(p):
        nu, s = p
        if nu <= 2.05 or s <= 0:
            return 1e10
        return -stats.t.logpdf(z, df=nu, scale=s).sum()

    nu, s = optimize.minimize(nll, [6.0, 1.0], method="Nelder-Mead").x
    return float(nu), float(s)
