# coding = utf-8
"""
Classic baselines for sparse field reconstruction (the comparison ladder that
reviewers in this area expect):

  Interp   -- linear / nearest / RBF interpolation from sensors to the grid
              (nearest == Voronoi reconstruction, Fukami et al. 2021 spirit).
  GappyPOD -- POD basis from training fields + least-squares fit at sensors
              (classic reduced-order sparse reconstruction, Everson & Sirovich).
  PINN     -- per-instance physics-informed net: fit sensors + PDE residual for
              EACH test field (physics baseline; accurate but slow, not amortized).

TRIDENT-no-physics (a Senseiver-style neural field) is produced by the main model
with physics disabled -- handled in engine.py, not here.
"""
import numpy as np
import torch

from .physics import RESIDUALS


class Interp:
    name_map = {"linear": "Interp-linear", "nearest": "Interp-nearest(Voronoi)", "rbf": "Interp-RBF"}

    def __init__(self, method="linear"):
        self.method = method
        self.NAME = self.name_map[method]

    def fit(self, train_ds):
        return self

    def reconstruct(self, coords, sidx, svals, aux=None):
        from scipy.interpolate import griddata, RBFInterpolator
        pts = coords[sidx]
        if self.method == "rbf":
            f = RBFInterpolator(pts, svals, kernel="thin_plate_spline", smoothing=1e-6)
            return f(coords).reshape(-1)
        out = griddata(pts, svals, coords, method=self.method)
        if np.isnan(out).any():                        # fill outside convex hull
            nn = griddata(pts, svals, coords, method="nearest")
            out = np.where(np.isnan(out), nn, out)
        return out.reshape(-1)


class GappyPOD:
    NAME = "GappyPOD"

    def __init__(self, r=32):
        self.r = r

    def fit(self, train_ds):
        U = train_ds.U                                 # (N,Q)
        self.mean = U.mean(0, keepdims=True)
        Uc = U - self.mean
        # economy SVD -> spatial modes Phi (Q, r)
        _, _, Vt = np.linalg.svd(Uc, full_matrices=False)
        self.Phi = Vt[: self.r].T                      # (Q, r)
        return self

    def reconstruct(self, coords, sidx, svals, aux=None):
        Phi_s = self.Phi[sidx]                          # (S, r)
        b = svals.reshape(-1) - self.mean.reshape(-1)[sidx]
        c, *_ = np.linalg.lstsq(Phi_s, b, rcond=None)   # (r,)
        return (self.Phi @ c + self.mean.reshape(-1))


class PINNInstance:
    NAME = "PINN (per-instance)"

    def __init__(self, pde, width=128, depth=4, n_freq=64, steps=2000, lr=1e-3,
                 w_phys=1.0, n_col=2000, device="cpu"):
        self.pde = pde; self.width = width; self.depth = depth; self.n_freq = n_freq
        self.steps = steps; self.lr = lr; self.w_phys = w_phys; self.n_col = n_col
        self.device = device
        self.res = RESIDUALS.get(pde)

    def fit(self, train_ds):
        return self

    def reconstruct(self, coords, sidx, svals, aux=None):
        from .model import FourierFeatures
        import torch.nn as nn
        dev = self.device
        d = coords.shape[1]
        ff = FourierFeatures(d, self.n_freq, 5.0, seed=2).to(dev)
        layers = []
        din = ff.out_dim
        for _ in range(self.depth):
            layers += [nn.Linear(din, self.width), nn.Tanh()]; din = self.width
        layers += [nn.Linear(din, 1)]
        net = nn.Sequential(*layers).to(dev)
        def u_fn(x):
            return net(ff(x))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        sched = torch.optim.lr_scheduler.StepLR(opt, max(1, self.steps // 4), 0.5)
        C = torch.tensor(coords, dtype=torch.float32, device=dev)
        xs = C[sidx]; ys = torch.tensor(svals.reshape(-1, 1), dtype=torch.float32, device=dev)
        aux_t = _aux_to_torch(aux, dev)
        for it in range(self.steps):
            opt.zero_grad()
            loss = ((u_fn(xs) - ys) ** 2).mean()
            if self.res is not None and self.w_phys > 0:
                ci = torch.randint(0, C.shape[0], (self.n_col,), device=dev)
                xa = _index_aux(aux_t, ci)
                r = self.res(u_fn, C[ci], xa)
                loss = loss + self.w_phys * (r ** 2).mean()
            loss.backward(); opt.step(); sched.step()
        with torch.no_grad():
            return u_fn(C).cpu().numpy().reshape(-1)


def _aux_to_torch(aux, dev):
    if aux is None:
        return {}
    out = {}
    for k, v in aux.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.tensor(v, dtype=torch.float32, device=dev)
        else:
            out[k] = v
    return out


def _index_aux(aux, idx):
    out = {}
    for k, v in aux.items():
        if torch.is_tensor(v) and v.dim() >= 1 and v.shape[0] == 0:
            out[k] = v
        elif torch.is_tensor(v) and v.dim() >= 2:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


class Kriging:
    """Ordinary-kriging-style GP regression per test field: RBF kernel with
    median-heuristic length scale + small nugget, fit on the sensors only.
    The geostatistics standard, especially expected on real weather data."""
    NAME = "Kriging(GP)"

    def fit(self, train_ds):
        self.coords = train_ds.coords

    def reconstruct(self, coords, sidx, svals, aux=None):
        xs = coords[sidx]
        d2s = ((xs[:, None, :] - xs[None, :, :]) ** 2).sum(-1)
        med = np.median(d2s[d2s > 0]) + 1e-12
        K = np.exp(-d2s / med) + 1e-6 * np.eye(len(sidx))
        mu = svals.mean()
        w = np.linalg.solve(K, svals - mu)
        d2q = ((coords[:, None, :] - xs[None, :, :]) ** 2).sum(-1)
        return np.exp(-d2q / med) @ w + mu
