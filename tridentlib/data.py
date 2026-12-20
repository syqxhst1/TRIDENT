# coding = utf-8
"""
Sparse-reconstruction datasets for TRIDENT.

A dataset yields many full fields on a shared grid. The task: reconstruct the
whole field from a sparse random subset of grid points (the "sensors"). Training
is amortized over many fields (supervised on the full field); at test the model
sees only sparse sensors, and the physics residual is computable everywhere.

A ReconDataset holds:
  coords : (Q, d)        grid-point coordinates (shared)
  U      : (N, Q)        full fields
  aux    : dict          per-point physics coefficients for the residual
                         darcy2d -> {'a': (N,Q), 'grad_a': (N,Q,2), 'f': float}
                         burgers1d/adv1d -> {'nu': float} or {'beta': float}
  pde    : str

Use --demo for synthetic data (no download). For real PDEBench, point --data_dir
at a folder with the .hdf5 files; the loader reads the 'tensor' (and 'nu') arrays.
"""
import numpy as np

try:
    import h5py
except Exception:
    h5py = None


class ReconDataset:
    def __init__(self, pde, coords, U, aux, grid_shape, groups=None):
        self.pde = pde
        self.coords = coords.astype(np.float32)
        self.U = U.astype(np.float32)
        self.aux = aux
        self.grid_shape = grid_shape
        self.Q = coords.shape[0]
        self.d = coords.shape[1]
        self.N = U.shape[0]
        self.groups = groups          # optional (N,) case id per sample

    def split(self, n_train):
        if self.groups is not None:
            # group-aware split: snap the cut to the nearest CASE boundary so
            # that frames of one operating condition never straddle train/test
            # (adjacent-frame leakage would inflate results).
            g = self.groups
            bounds = [i for i in range(1, self.N) if g[i] != g[i - 1]] + [self.N]
            n_train = min(bounds, key=lambda b: abs(b - n_train))
            print(f"  [split] group-aware cut at {n_train} "
                  f"({len(set(g[:n_train]))} cases | {len(set(g[n_train:]))} cases)")
        a = ReconDataset(self.pde, self.coords, self.U[:n_train], _slice_aux(self.aux, 0, n_train),
                         self.grid_shape, None if self.groups is None else self.groups[:n_train])
        b = ReconDataset(self.pde, self.coords, self.U[n_train:], _slice_aux(self.aux, n_train, None),
                         self.grid_shape, None if self.groups is None else self.groups[n_train:])
        return a, b


def _slice_aux(aux, i, j):
    out = {}
    for k, v in aux.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == aux.get("_N", v.shape[0]):
            out[k] = v[i:j]
        else:
            out[k] = v
    return out


def sample_sensors(Q, n_sensors, rng):
    return rng.choice(Q, size=min(n_sensors, Q), replace=False)


# --------------------------------------------------------------------------- #
def load_recon(pde, path=None, n=1000, sub=2, demo=False, seed=0, sub_x=None, sub_y=None, sub_t=None):
    if demo:
        return _demo(pde, n, seed)
    if path is None:
        path = find_data_dir()
    if path is None:
        raise FileNotFoundError(
            "no DATA directory found in the package or working directory. "
            "Pass --data_dir explicitly, or use --demo for toy data. "
            "REFUSING to silently fall back to demo data.")
    print(f"  [data] dir={path}")
    if h5py is None:
        raise RuntimeError("h5py not available")
    import os
    if pde == "firetemp2d":
        return _load_fire_temp(path, n, sub_x or 4, sub_y or 1, sub_t or 3)
    keys = {"darcy2d": ["Darcy"], "burgers1d": ["Burgers"], "adv1d": ["Advection"],
            "reacdiff1d": ["ReacDiff"], "diffsorp1d": ["diff-sorp", "diff_sorp", "sorp", "sorption"],
            "swe2d": ["rdb", "SWE", "shallow"],
            "diffreact2d": ["diff-react", "diff_react"],
            "cfdtemp2d": ["2D_CFD"], "cfdtemp3d": ["3D_CFD", "Turb_M"], "temp2d": ["t2m", "temp", "era5", "ERA5", "2m_temperature"]}[pde]
    fp = None
    for fn in sorted(os.listdir(path)):
        if any(k in fn for k in keys) and fn.endswith((".hdf5", ".h5", ".nc")):
            fp = os.path.join(path, fn); break
    if fp is None:
        import os as _os
        if pde == "temp2d":      # CDS downloads have opaque names -> accept any .nc
            ncs = sorted([x for x in _os.listdir(path) if x.endswith(".nc")])
            if ncs:
                fp = _os.path.join(path, ncs[0])
                print(f"  [data] temp2d fallback: using {ncs[0]}")
        if fp is None:
            listing = ", ".join(sorted(_os.listdir(path))[:20])
            raise FileNotFoundError(f"no {keys} file in {path}. Files there: [{listing}]")
    if pde in ("diffsorp1d", "swe2d", "diffreact2d"):
        return _load_grouped(pde, fp, n, sub)
    if pde == "cfdtemp2d":
        return _load_cfd_temp(fp, n, sub)
    if pde == "cfdtemp3d":
        return _load_cfd3d_temp(fp, n, sub, sub_t)
    if pde == "temp2d":
        return _load_real_temp(fp, n, sub)
    with h5py.File(fp, "r") as f:
        tensor = f["tensor"]
        if pde == "darcy2d" and tensor.ndim == 4:
            u = tensor[:n, 0, ::sub, ::sub]
        else:
            u = tensor[:n, ::sub, ::sub]
        nu = f["nu"][:n, ::sub, ::sub] if pde == "darcy2d" and "nu" in f else None
        xc = np.array(f["x-coordinate"]).reshape(-1) if "x-coordinate" in f else None
        yc = np.array(f["y-coordinate"]).reshape(-1) if "y-coordinate" in f else None
        tcf = np.array(f["t-coordinate"]).reshape(-1) if "t-coordinate" in f else None
    import re
    fn_base = os.path.basename(fp)
    m_nu = re.search(r"Nu([0-9.]+)", fn_base)
    m_beta = re.search(r"beta([0-9.]+)", fn_base)
    nu_file = float(m_nu.group(1).rstrip(".")) if m_nu else None
    beta_file = float(m_beta.group(1).rstrip(".")) if m_beta else None
    print(f"  [data] file={fn_base}  nu={nu_file}  beta={beta_file}")
    if pde == "darcy2d":
        a = nu if nu is not None else np.ones_like(u)
        H, W = u.shape[1], u.shape[2]
        xs = (xc[::sub] if xc is not None else np.linspace(0, 1, H))
        ys = (yc[::sub] if yc is not None else np.linspace(0, 1, W))
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        coords = np.stack([X.ravel(), Y.ravel()], 1)
        gax, gay = np.gradient(a, xs, ys, axis=(1, 2))
        grad_a = np.stack([gax.reshape(len(u), -1), gay.reshape(len(u), -1)], -1)
        aux = {"a": a.reshape(len(u), -1, 1), "grad_a": grad_a, "f": 1.0, "_N": len(u)}
        return ReconDataset(pde, coords, u.reshape(len(u), -1), aux, (H, W))
    else:  # 1D time-dependent -> reconstruct u(x,t)
        N, T, Xn = u.shape
        if tcf is not None:
            tc = tcf[:  (u.shape[1] * sub):sub][:T]
        else:
            tc = np.linspace(0, 2, T)
        xs = (xc[::sub] if xc is not None else np.linspace(0, 1, Xn))
        Xg, Tg = np.meshgrid(xs, tc, indexing="ij")
        coords = np.stack([Xg.ravel(), Tg.ravel()], 1)
        U = np.transpose(u, (0, 2, 1)).reshape(N, -1)  # (N, X*T) matching (x,t)
        # PDEBench 1D Burgers PDE: u_t + u u_x = (nu/pi) u_xx  -> effective diffusion nu/pi
        nu_eff = (nu_file / np.pi) if (pde == "burgers1d" and nu_file is not None) else \
                 (nu_file if nu_file is not None else 0.01)
        beta = beta_file if (pde == "adv1d" and beta_file is not None) else 1.0
        m_rho = re.search(r"Rho([0-9.]+)", fn_base)
        rho = float(m_rho.group(1).rstrip(".")) if m_rho else 1.0
        aux = {"nu": nu_eff, "beta": beta, "rho": rho,
               "dx": float(xs[1] - xs[0]), "dt": float(tc[1] - tc[0]), "_N": N}
        return ReconDataset(pde, coords, U, aux, (Xn, T))


# --------------------------------------------------------------------------- #
# Demo synthetic generators (clean residuals -> convergent validation)
# --------------------------------------------------------------------------- #
def _demo(pde, n, seed):
    rng = np.random.default_rng(seed)
    if pde == "adv1d":
        xs = np.linspace(0, 1, 24)
        time = np.linspace(0, 1, 24)
        xgrid, tgrid = np.meshgrid(xs, time, indexing="ij")
        coords = np.stack([xgrid.ravel(), tgrid.ravel()], 1)
        phase = rng.uniform(0, 2 * np.pi, (n, 1))
        fields = np.sin(2 * np.pi * (coords[:, 0] - coords[:, 1]) + phase)
        aux = {"beta": 1.0, "dx": xs[1], "dt": time[1], "_N": n}
        return ReconDataset(pde, coords, fields, aux, xgrid.shape)
    if pde == "burgers1d":
        return _demo_burgers(n, rng)
    if pde == "darcy2d":
        return _demo_darcy(n, rng)
    if pde == "poisson2d":
        return _demo_poisson(n, rng)
    raise ValueError(f"no synthetic data for {pde}; use adv1d, burgers1d or darcy2d")


def _demo_poisson(n, rng, m=20):
    """Fields u = sum c_k sin(kx)sin(ly) on [0,1]^2 with matching f=-Δu (known)."""
    xs = np.linspace(0, 1, m); X, Y = np.meshgrid(xs, xs, indexing="ij")
    coords = np.stack([X.ravel(), Y.ravel()], 1)
    U, F = [], []
    for _ in range(n):
        u = np.zeros_like(X); f = np.zeros_like(X)
        for _ in range(3):
            k, l = rng.integers(1, 4, size=2); c = rng.uniform(-1, 1)
            u += c * np.sin(k * np.pi * X) * np.sin(l * np.pi * Y)
            f += c * ((k * np.pi) ** 2 + (l * np.pi) ** 2) * np.sin(k * np.pi * X) * np.sin(l * np.pi * Y)
        U.append(u.ravel())
    aux = {"f": 0.0, "_N": n}  # residual uses per-sample f -> store separately
    ds = ReconDataset("poisson2d", coords, np.array(U), aux, (m, m))
    return ds


def _demo_burgers(n, rng, nu=0.02, nx=64, nt=40):
    x = np.linspace(-1, 1, nx, endpoint=False); dx = x[1] - x[0]
    steps = 800; dt = 1.0 / steps; keep = steps // nt
    tc = []; allU = []
    for s in range(n):
        u = sum(rng.uniform(-1, 1) * np.sin((m + 1) * np.pi * x + rng.uniform(0, 6.28)) for m in range(3))
        u = u / (np.abs(u).max() + 1e-8)
        snaps = [u.copy()]; ts = [0.0]
        for it in range(1, steps + 1):
            up, um = np.roll(u, -1), np.roll(u, 1)
            ux = np.where(u >= 0, (u - um) / dx, (up - u) / dx)
            uxx = (up - 2 * u + um) / dx ** 2
            u = u + dt * (-u * ux + nu * uxx)
            if it % keep == 0:
                snaps.append(u.copy()); ts.append(it * dt)
        U = np.array(snaps)                       # (T, X)
        allU.append(U.T.ravel())                  # (X*T,) ordered (x,t)
        tc = np.array(ts)
    Xg, Tg = np.meshgrid(x, tc, indexing="ij")
    coords = np.stack([Xg.ravel(), Tg.ravel()], 1)
    aux = {"nu": nu, "dx": float(x[1] - x[0]), "dt": float(tc[1] - tc[0]), "_N": n}
    return ReconDataset("burgers1d", coords, np.array(allU), aux, (nx, len(tc)))


def _demo_darcy(n, rng, m=24, f=1.0):
    import scipy.sparse as sp, scipy.sparse.linalg as spla
    xs = np.linspace(0, 1, m); h = xs[1] - xs[0]
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    coords = np.stack([X.ravel(), Y.ravel()], 1)
    idx = lambda i, j: i * m + j
    U, A, GA = [], [], []
    for s in range(n):
        a = np.full((m, m), 0.5)
        for _ in range(rng.integers(1, 3)):
            i0, j0 = rng.integers(2, m - 6, size=2)
            a[i0:i0 + 4, j0:j0 + 4] = rng.choice([2.0, 4.0])
        r, c, v, b = [], [], [], np.zeros(m * m)
        for i in range(m):
            for j in range(m):
                k = idx(i, j)
                if i in (0, m - 1) or j in (0, m - 1):
                    r.append(k); c.append(k); v.append(1.0)
                else:
                    d = 0.0
                    for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                        af = 0.5 * (a[i, j] + a[i + di, j + dj]) / h ** 2
                        r.append(k); c.append(idx(i + di, j + dj)); v.append(af); d -= af
                    r.append(k); c.append(k); v.append(d); b[k] = -f
        u = spla.spsolve(sp.csr_matrix((v, (r, c)), shape=(m * m, m * m)), b).reshape(m, m)
        gax, gay = np.gradient(a, xs, xs)
        U.append(u.ravel()); A.append(a.ravel()); GA.append(np.stack([gax.ravel(), gay.ravel()], -1))
    aux = {"a": np.array(A)[..., None], "grad_a": np.array(GA), "f": f, "_N": n}
    return ReconDataset("darcy2d", coords, np.array(U), aux, (m, m))


def find_data_dir():
    """Check the package and working directory, never unrelated ancestors."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for parent in (root, os.getcwd()):
        candidate = os.path.join(parent, "DATA")
        if os.path.isdir(candidate):
            return candidate
    return None


def _load_grouped(pde, fp, n, sub):
    """PDEBench group-format files ('0000','0001',... each with 'data' and grid).
    diffusion-sorption: data (T,X); shallow-water rdb: (T,H,W,1);
    2D diffusion-reaction: (T,H,W,2) -> we reconstruct channel 0 (activator).
    Subsampling happens AT READ TIME (h5py slicing) so multi-GB files don't
    blow up memory."""
    import os
    with h5py.File(fp, "r") as f:
        gkeys = sorted([k for k in f.keys() if k.isdigit()])[:n]
        if not gkeys:
            raise RuntimeError(f"no numeric groups in {fp}; keys={list(f.keys())[:5]}")
        g0 = f[gkeys[0]]
        xs = np.array(g0["grid"]["x"]).reshape(-1)
        tc = np.array(g0["grid"]["t"]).reshape(-1)
        ys = np.array(g0["grid"]["y"]).reshape(-1) if "y" in g0["grid"] else None
        U = []
        for k in gkeys:
            d = f[k]["data"]
            if d.ndim == 2:                      # diffsorp (T,X)
                U.append(np.array(d[::sub, ::sub], dtype=np.float32))
            elif d.ndim == 3:                    # (T,H,W)
                U.append(np.array(d[::sub, ::sub, ::sub], dtype=np.float32))
            else:                                # (T,H,W,C) -> channel 0
                U.append(np.array(d[::sub, ::sub, ::sub, 0], dtype=np.float32))
    arr = np.stack(U)
    N = arr.shape[0]
    print(f"  [data] file={os.path.basename(fp)}  groups={N}  sub-sampled={arr.shape[1:]}")
    if pde == "diffsorp1d":
        u = arr                                   # (N,T,X)
        T, Xn = u.shape[1], u.shape[2]
        xs2, tc2 = xs[::sub][:Xn], tc[::sub][:T]
        Xg, Tg = np.meshgrid(xs2, tc2, indexing="ij")
        coords = np.stack([Xg.ravel(), Tg.ravel()], 1)
        Uo = np.transpose(u, (0, 2, 1)).reshape(N, -1)
        # PDEBench diffusion-sorption constants (Freundlich): D=5e-4, phi=0.29,
        # rho_s=2880, k=3.5e-4, nf=0.874  ->  R(u)=1+((1-phi)/phi) rho_s k nf u^(nf-1)
        phi, rho_s, kf, nf, D = 0.29, 2880.0, 3.5e-4, 0.874, 5e-4
        c = (1 - phi) / phi * rho_s * kf * nf
        aux = {"D": D, "sorp_c": c, "sorp_nf": nf,
               "dx": float(xs2[1] - xs2[0]), "dt": float(tc2[1] - tc2[0]), "_N": N}
        return ReconDataset(pde, coords, Uo, aux, (Xn, T))
    else:  # swe2d / diffreact2d: scalar h or activator channel; system PDE -> physics N/A
        u = arr                                   # (N,T,H,W)
        T, H, W = u.shape[1], u.shape[2], u.shape[3]
        xs2 = xs[::sub][:H]; ys2 = (ys if ys is not None else xs)[::sub][:W]; tc2 = tc[::sub][:T]
        Xg, Yg, Tg = np.meshgrid(xs2, ys2, tc2, indexing="ij")
        coords = np.stack([Xg.ravel(), Yg.ravel(), Tg.ravel()], 1)
        Uo = np.transpose(u, (0, 2, 3, 1)).reshape(N, -1)   # (N, H*W*T) as (x,y,t)
        aux = {"_N": N}
        return ReconDataset(pde, coords, Uo, aux, (H, W, T))


def _load_cfd_temp(fp, n, sub):
    """PDEBench 2D compressible-CFD file -> temperature T = pressure/density
    (ideal gas, up to a constant). Fields shaped (N, T, H, W). Reconstruction of
    T(x,y,t); the NS system is not closed by T alone -> physics rows are N/A."""
    import os
    with h5py.File(fp, "r") as f:
        p = np.array(f["pressure"][:n, ::sub, ::sub, ::sub], dtype=np.float32)
        d = np.array(f["density"][:n, ::sub, ::sub, ::sub], dtype=np.float32)
        xs = np.array(f["x-coordinate"]).reshape(-1)[::sub]
        ys = np.array(f["y-coordinate"]).reshape(-1)[::sub]
        tcf = np.array(f["t-coordinate"]).reshape(-1) if "t-coordinate" in f else None
    Tfield = p / np.clip(d, 1e-8, None)
    N, T, H, W = Tfield.shape
    xs, ys = xs[:H], ys[:W]
    tc = (tcf[::sub][:T] if tcf is not None else np.linspace(0, 1, T))
    print(f"  [data] file={os.path.basename(fp)}  T=p/rho  fields={Tfield.shape}")
    Xg, Yg, Tg = np.meshgrid(xs, ys, tc, indexing="ij")
    coords = np.stack([Xg.ravel(), Yg.ravel(), Tg.ravel()], 1)
    U = np.transpose(Tfield, (0, 2, 3, 1)).reshape(N, -1)     # (x,y,t) ordering
    return ReconDataset("cfdtemp2d", coords, U, {"_N": N}, (H, W, T))


def _load_cfd3d_temp(fp, n, sub, sub_t=None):
    """PDEBench 3D compressible (turbulent) CFD.
    Each field is ONE 3D spatial snapshot T(x,y,z) = pressure/density at a
    fixed time, so the reconstruction domain is genuinely 3D (d=3, no time
    axis). Fields shaped (N, T, X, Y, Z) in the file.
      sub   : spatial stride (64^3 -> 32^3 with sub=2; 128^3 -> 32^3 with sub=4)
      sub_t : None -> only the LAST time step (most developed flow);
              k    -> every k-th step counted back from the last one.
    Several snapshots of one simulation are tagged with the same group id, so
    ReconDataset.split() keeps a simulation entirely in train OR test."""
    import os
    with h5py.File(fp, "r") as f:
        keys = list(f.keys())
        print(f"  [data] file={os.path.basename(fp)}  keys={keys}")
        dset = f["density"]
        print(f"  [data] density shape={dset.shape} dtype={dset.dtype} chunks={dset.chunks}")
        Ns, T = dset.shape[0], dset.shape[1]
        if sub_t is None:
            tidx = [T - 1]
        else:
            tidx = list(range(T - 1, -1, -int(sub_t)))[::-1]
        ns = int(min(Ns, max(1, int(np.ceil(n / len(tidx))))))
        print(f"  [data] {ns} simulations x {len(tidx)} snapshots (t-index {tidx}) , spatial stride {sub}")
        P, D = [], []
        for t in tidx:
            P.append(np.array(f["pressure"][:ns, t, ::sub, ::sub, ::sub], dtype=np.float32))
            D.append(np.array(f["density"][:ns, t, ::sub, ::sub, ::sub], dtype=np.float32))
            print(f"    read t={t}  {P[-1].shape}", flush=True)
        def _c(name, m):
            if name in f:
                return np.array(f[name]).reshape(-1)[::sub][:m]
            return np.linspace(0, 1, m, endpoint=False)
        P = np.stack(P, 1); D = np.stack(D, 1)                 # (ns, nt, X, Y, Z)
        X, Y, Z = P.shape[2:]
        xs, ys, zs = _c("x-coordinate", X), _c("y-coordinate", Y), _c("z-coordinate", Z)
    Tf = P / np.clip(D, 1e-8, None)
    nt = Tf.shape[1]
    U = Tf.reshape(ns * nt, X * Y * Z)                          # simulation-major order
    groups = np.repeat(np.arange(ns), nt)
    Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.stack([Xg.ravel(), Yg.ravel(), Zg.ravel()], 1).astype(np.float32)
    print(f"  [data] cfdtemp3d: {U.shape[0]} fields of {X}x{Y}x{Z} (Q={X*Y*Z}), T=p/rho "
          f"range [{U.min():.3g}, {U.max():.3g}]")
    return ReconDataset("cfdtemp3d", coords, U.astype(np.float32), {"_N": U.shape[0]}, (X, Y, Z),
                        groups if nt > 1 else None)


def _load_real_temp(fp, n, sub):
    """Real-world gridded temperature from a NetCDF-4/HDF5 file (e.g. ERA5 2m
    temperature). Finds a 3D variable (time, lat, lon); EVERY TIME SNAPSHOT is
    one 2D field, so a year of hourly data = thousands of amortization fields.
    No governing closed-form PDE -> physics rows are N/A (real-data showcase)."""
    import os
    names = ["t2m", "2m_temperature", "temperature", "air", "tas", "T2M", "stl1"]
    with h5py.File(fp, "r") as f:
        var = None
        def visit(name, obj):
            nonlocal var
            if var is None and isinstance(obj, h5py.Dataset) and obj.ndim == 3:
                base = name.split("/")[-1]
                if base in names or (obj.size > 1e5 and base not in ("latitude", "longitude", "time")):
                    var = name
        f.visititems(visit)
        if var is None:
            raise RuntimeError(f"no 3D temperature variable found in {fp}; "
                               f"top keys={list(f.keys())}")
        raw = f[var]
        N = min(n, raw.shape[0])
        u = np.array(raw[:N, ::sub, ::sub], dtype=np.float32)
        def _axis(cands):
            for c in cands:
                if c in f:
                    return np.array(f[c]).reshape(-1)
            return None
        la = _axis(["latitude", "lat"]); lo = _axis(["longitude", "lon"])
    # scale/offset (NetCDF packing) if present
    H, W = u.shape[1], u.shape[2]
    xs = (np.linspace(0, 1, H) if la is None else
          (la[::sub][:H] - la.min()) / (np.ptp(la) + 1e-9))
    ys = (np.linspace(0, 1, W) if lo is None else
          (lo[::sub][:W] - lo.min()) / (np.ptp(lo) + 1e-9))
    print(f"  [data] file={os.path.basename(fp)}  var={var}  fields=({N},{H},{W})")
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    coords = np.stack([X.ravel(), Y.ravel()], 1)
    return ReconDataset("temp2d", coords, u.reshape(N, -1), {"_N": N}, (H, W))


def _load_fire_temp(path, n, sub_x, sub_y, sub_t):
    """Tunnel-fire CFD dataset (fireData): 50 cases of {power MW} x {vent m/s},
    each a float64 array (35, 3041, 401, 3) where axis2 slots 0/1 hold the X/Y
    coordinates and 2: holds 399 time frames. Only channel 0 (temperature)
    is used; no meanings are assumed for the other channels. Task:
    per-frame 2D temperature reconstruction from sparse sensors.
    Reads via mmap; removes duplicate cases by sampled temperature fingerprint;
    anisotropic subsampling (sub_x/sub_y/sub_t);
    coordinates normalized to [0,1]; per-case group ids enable leak-free
    group-aware splits."""
    import os, re, glob as _glob
    cands = [os.path.join(path, "fireData"), path]
    fdir = next((c for c in cands if os.path.isdir(c) and
                 _glob.glob(os.path.join(c, "*mw*.npy"))), None)
    if fdir is None:
        raise FileNotFoundError(f"no fireData .npy files under {cands}")
    files = _glob.glob(os.path.join(fdir, "*.npy"))

    def _meta(fp):
        b = os.path.basename(fp)
        mp = re.search(r"([\d.]+)\s*mw", b, re.I)
        mv = re.search(r"mw-([\d.]+)-", b, re.I)
        return (float(mp.group(1)) if mp else -1.0,
                float(mv.group(1).rstrip(".")) if mv else -1.0)

    files.sort(key=_meta)                       # numeric (power, vent) order
    rng = np.random.default_rng(0)
    files = [files[i] for i in rng.permutation(len(files))]   # deterministic case shuffle

    # single pass: shape check, duplicate detection via 512 seeded random probe
    # points (robust to layout; catches the known bytewise-identical 8mw pair),
    # then strided mmap read of the temperature channel only
    U_list, groups, shp0, seen = [], [], None, {}
    xs = ys = idx = None
    ci = 0
    for fp in files:
        raw = np.load(fp, mmap_mode="r")
        if shp0 is None:
            shp0 = raw.shape
            xs = np.asarray(raw[0, ::sub_x, 0, 0], dtype=np.float64)
            ys = np.asarray(raw[::sub_y, 0, 1, 0], dtype=np.float64)
            rs = np.random.default_rng(123)
            idx = (rs.integers(0, shp0[0], 512), rs.integers(0, shp0[1], 512),
                   rs.integers(2, shp0[2], 512))
        elif raw.shape != shp0:
            print(f"  [data] shape mismatch {raw.shape} vs {shp0} -> skipping {os.path.basename(fp)}")
            continue
        fpr = np.asarray(raw[idx[0], idx[1], idx[2], 0], dtype=np.float64).tobytes()
        if fpr in seen:
            print(f"  [data] duplicate of {os.path.basename(seen[fpr])} -> skipping {os.path.basename(fp)}")
            continue
        seen[fpr] = fp
        temp = np.asarray(raw[::sub_y, ::sub_x, 2::sub_t, 0], dtype=np.float32)  # (Y,X,T)
        temp = np.transpose(temp, (2, 0, 1))                                     # (T,Y,X)
        U_list.append(temp.reshape(temp.shape[0], -1))
        groups += [ci] * temp.shape[0]
        ci += 1
        if sum(u.shape[0] for u in U_list) >= n:
            break
    keep = list(seen.values())
    U = np.concatenate(U_list, 0)[:n]
    groups = np.asarray(groups[:U.shape[0]])
    Yn, Xn = len(ys), len(xs)
    xn = (xs - xs.min()) / (np.ptp(xs) + 1e-9)
    yn = (ys - ys.min()) / (np.ptp(ys) + 1e-9)
    Yg, Xg = np.meshgrid(yn, xn, indexing="ij")
    coords = np.stack([Xg.ravel(), Yg.ravel()], 1)
    print(f"  [data] fireData: {len(keep)} unique cases, N={U.shape[0]} frames, "
          f"grid=({Yn},{Xn}) Q={Yn*Xn}, T-range=[{U.min():.1f},{U.max():.1f}]")
    return ReconDataset("firetemp2d", coords, U, {"_N": U.shape[0]}, (Yn, Xn), groups=groups)
