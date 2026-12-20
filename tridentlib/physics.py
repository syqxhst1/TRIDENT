# coding = utf-8
"""
PDE residual operators for TRIDENT.

A residual takes a differentiable field function u_fn: (N,d)->(N,1), a set of
collocation coordinates x (requires_grad), and an `aux` dict carrying any known
coefficients (viscosity nu; Darcy permeability a and its gradient; source f).
It returns the pointwise PDE residual r(x) whose ideal value is 0.

The residual is the single signal TRIDENT reuses three ways:
  (I1) a training loss / test-time refinement objective,
  (I2) an anchor for the uncertainty head,
  (I3) the acquisition score for active sensing (measure where |r| is largest).
"""
import torch


def _grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y),
                               create_graph=True, retain_graph=True)[0]


def burgers1d_residual(u_fn, x, aux):
    """u_t + u u_x - nu u_xx ; x columns = (x, t)."""
    x = x.clone().requires_grad_(True)
    u = u_fn(x)
    g = _grad(u, x)
    u_x, u_t = g[:, 0:1], g[:, 1:2]
    u_xx = _grad(u_x, x)[:, 0:1]
    nu = aux["nu"]
    return u_t + u * u_x - nu * u_xx


def advection1d_residual(u_fn, x, aux):
    """u_t + beta u_x ; x columns = (x, t)."""
    x = x.clone().requires_grad_(True)
    u = u_fn(x)
    g = _grad(u, x)
    return g[:, 1:2] + aux.get("beta", 1.0) * g[:, 0:1]


def poisson2d_residual(u_fn, x, aux):
    """-(u_xx + u_yy) - f ; x columns = (x, y). Constant-coefficient demo PDE."""
    x = x.clone().requires_grad_(True)
    u = u_fn(x)
    g = _grad(u, x)
    u_xx = _grad(g[:, 0:1], x)[:, 0:1]
    u_yy = _grad(g[:, 1:2], x)[:, 1:2]
    f = aux.get("f", 1.0)
    return -(u_xx + u_yy) - f


def darcy2d_residual(u_fn, x, aux):
    """-div(a grad u) - f = -(a (u_xx+u_yy) + a_x u_x + a_y u_y) - f.
    aux must carry per-point 'a' (N,1), 'grad_a' (N,2), 'f' (scalar or (N,1)),
    evaluated at the SAME collocation points x (precomputed from the grid)."""
    x = x.clone().requires_grad_(True)
    u = u_fn(x)
    g = _grad(u, x)
    u_x, u_y = g[:, 0:1], g[:, 1:2]
    u_xx = _grad(u_x, x)[:, 0:1]
    u_yy = _grad(u_y, x)[:, 1:2]
    a = aux["a"]
    ax, ay = aux["grad_a"][:, 0:1], aux["grad_a"][:, 1:2]
    f = aux.get("f", 1.0)
    return -(a * (u_xx + u_yy) + ax * u_x + ay * u_y) - f


RESIDUALS = {
    "burgers1d": burgers1d_residual,
    "adv1d": advection1d_residual,
    "poisson2d": poisson2d_residual,
    "darcy2d": darcy2d_residual,
}


# --------------------------------------------------------------------------- #
# INNOVATION A -- discretization-consistent residuals.
# The data was produced by a GRID solver, so the true field satisfies the
# DISCRETE equations, not our autograd continuum operator. Evaluating physics
# with the SAME conservative finite-difference stencil makes the physics loss
# and the data loss share the same minimizer (true field -> residual ~ 0),
# turning a systematic gradient conflict into two roads to one destination.
# Also ~10x cheaper: no second-order autograd.
# --------------------------------------------------------------------------- #
def darcy2d_residual_fd(u, a, f=1.0, h=None):
    """Conservative 5-point FD residual of -div(a grad u) - f on the interior.
    u, a: (H, W) tensors (physical units). Returns (H-2, W-2) residual."""
    if h is None:
        h = 1.0 / (u.shape[-1] - 1)
    uc = u[..., 1:-1, 1:-1]
    aE = 0.5 * (a[..., 1:-1, 1:-1] + a[..., 1:-1, 2:])
    aW = 0.5 * (a[..., 1:-1, 1:-1] + a[..., 1:-1, :-2])
    aN = 0.5 * (a[..., 1:-1, 1:-1] + a[..., 2:, 1:-1])
    aS = 0.5 * (a[..., 1:-1, 1:-1] + a[..., :-2, 1:-1])
    div = (aE * (u[..., 1:-1, 2:] - uc) - aW * (uc - u[..., 1:-1, :-2])
           + aN * (u[..., 2:, 1:-1] - uc) - aS * (uc - u[..., :-2, 1:-1])) / h ** 2
    return -div - f


RESIDUALS_FD = {"darcy2d": darcy2d_residual_fd}


def burgers1d_residual_fd(u, nu, dx, dt):
    """Central-difference residual of u_t + u u_x - nu u_xx on the interior.
    u: (X, T) grid tensor (x-major, matching the loader's (x,t) ordering)."""
    u_t = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dt)
    u_x = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dx)
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx ** 2
    return u_t + u[1:-1, 1:-1] * u_x - nu * u_xx


def adv1d_residual_fd(u, beta, dx, dt):
    """Central-difference residual of u_t + beta u_x on the interior."""
    u_t = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dt)
    u_x = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dx)
    return u_t + beta * u_x


def reacdiff1d_residual(u_fn, x, aux):
    """u_t - nu u_xx - rho u(1-u) ; x columns = (x, t)."""
    x = x.clone().requires_grad_(True)
    u = u_fn(x)
    g = _grad(u, x)
    u_xx = _grad(g[:, 0:1], x)[:, 0:1]
    return g[:, 1:2] - aux["nu"] * u_xx - aux["rho"] * u * (1 - u)


def diffsorp1d_residual(u_fn, x, aux):
    """R(u) u_t - D u_xx with Freundlich retardation R(u) = 1 + c*u^(nf-1)."""
    x = x.clone().requires_grad_(True)
    u = u_fn(x)
    g = _grad(u, x)
    u_xx = _grad(g[:, 0:1], x)[:, 0:1]
    R = 1.0 + aux["sorp_c"] * torch.clamp(u, min=1e-6) ** (aux["sorp_nf"] - 1.0)
    return R * g[:, 1:2] - aux["D"] * u_xx


RESIDUALS["reacdiff1d"] = reacdiff1d_residual
RESIDUALS["diffsorp1d"] = diffsorp1d_residual


def reacdiff1d_residual_fd(u, nu, rho, dx, dt):
    u_t = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dt)
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx ** 2
    uc = u[1:-1, 1:-1]
    return u_t - nu * u_xx - rho * uc * (1 - uc)


def diffsorp1d_residual_fd(u, D, c, nf, dx, dt):
    u_t = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dt)
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx ** 2
    uc = torch.clamp(u[1:-1, 1:-1], min=1e-6)
    R = 1.0 + c * uc ** (nf - 1.0)
    return R * u_t - D * u_xx
