"""Needle optimization: designs that choose their own number of layers
(new in 0.14.0).

`inverse_design` and `robustify` move the thicknesses (and indices) of
a stack with a fixed number of layers. The needle method (A. V.
Tikhonravov, M. K. Trubetskov and G. W. DeBell, Appl. Opt. 35, 5493
(1996)), the standard synthesis method of commercial thin-film design
programs, also decides how many layers there are and of which
material. With a fixed set of deposition materials it repeats two
steps:

1. Refine: a local search over the thicknesses, the materials fixed
   (bounded quasi-Newton, L-BFGS-B, with the exact gradients of this
   package). Layers that shrink below `t_min` are removed, and the
   neighbors of the same material that this brings together are
   merged.
2. Insert a needle: the derivative of the merit with respect to the
   thickness of a layer of another material inserted at depth z,
   evaluated at zero thickness, is the needle function P(z). It is
   computed exactly, as the gradient of the merit with respect to a
   layer of thickness 0 placed at z (a zero-thickness layer changes
   nothing, so the merit is unchanged and its derivative is the needle
   function). The needle goes where P is largest, with the thickness
   that a one-dimensional search finds best.

The method stops when no needle at any depth, of any material, raises
the merit by more than `tol` per micrometer: the design is then
"needle optimal" (no first-order improvement by adding a layer), or
when it reaches `max_layers`. The merit never decreases from one
iteration to the next (the tests check this). Like every local method
it can end in a local optimum; it finds the number of layers, not a
proof of the global best.

Anchors in the tests: the needle function equals a finite difference
of the merit with a thin needle inserted (to 1e-6 relative); the
method recovers the closed-form single-layer antireflection optimum
when that material is offered, and improves on the best fixed-layer
design from the same start in a broadband antireflection problem.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from . import adjoint
from .merits import model_merit_and_grad

__all__ = ["NeedleResult", "needle_function", "needle_design"]


@dataclasses.dataclass
class NeedleResult:
    """Result of `needle_design`.

    t : layer thicknesses (um), from the incidence side.
    layers : the material of each layer (indices into `materials`).
    merit : the final merit.
    history : the merit after each refinement (non-decreasing).
    n_needles : needles inserted.
    needle_optimal : True when the last scan found no needle that raises
        the merit by more than `tol` per um (False when the run stopped
        at `max_layers` or `max_iter`).
    max_needle : the largest needle derivative of the last scan (per
        um of needle thickness).
    """

    t: np.ndarray
    layers: np.ndarray
    merit: float
    history: np.ndarray
    n_needles: int
    needle_optimal: bool
    max_needle: float


def _prepare(lam, materials):
    lam = np.asarray(lam, dtype=float).ravel()
    mats = []
    for m in materials:
        a = np.asarray(m, dtype=float)
        if a.ndim == 0:
            a = np.full(lam.shape, float(a))
        if a.shape != lam.shape or not np.all(np.isfinite(a)) \
                or np.any(a <= 0):
            raise ValueError("each material is a positive real index, one "
                             "number or one per wavelength")
        mats.append(a)
    if len(mats) < 2:
        raise ValueError("give at least two materials")
    return lam, np.array(mats)


def _evaluator(lam, mats, w, const, model, n_inc, n_sub):
    if (model is None) == (w is None):
        raise ValueError("give linear weights (w, const) or model=, "
                         "not both")
    if model is not None and model.kext is not None \
            and np.ndim(model.kext) == 2:
        raise ValueError("per-layer kext cannot follow layers that are "
                         "added and removed; give None or one (L,) array")

    def f(t, layers):
        S = mats[np.asarray(layers, dtype=int)]
        n0 = np.ones(len(t))
        if model is None:
            J, gt, _ = adjoint.merit_and_grad(lam, t, n0, S, w, const,
                                              n_inc=n_inc, n_sub=n_sub)
        else:
            J, gt, _ = model_merit_and_grad(model, lam, t, n0, S,
                                            n_inc=n_inc, n_sub=n_sub)
        return float(J), np.asarray(gt, dtype=float)
    return f


def _needles(f, t, layers, n_mat, dz):
    """All candidate needles: (derivative, layer index, depth in that
    layer, material). Depths run from the top of each layer (the
    incidence side) in steps of at most dz, both ends included."""
    out = []
    for i, (ti, mi) in enumerate(zip(t, layers)):
        k = max(1, int(np.ceil(ti / dz)))
        for z in np.linspace(0.0, ti, k + 1):
            for m in range(n_mat):
                if m == mi:
                    continue
                tt = np.concatenate([t[:i], [z, 0.0, ti - z], t[i + 1:]])
                ll = np.concatenate([layers[:i], [mi, m, mi],
                                     layers[i + 1:]])
                out.append((f(tt, ll)[1][i + 1], i, float(z), m))
    return out


def needle_function(lam, materials, t, layers, w=None, const=None,
                    model=None, n_inc=1.0, n_sub=1.0, dz: float = 0.002):
    """The needle function of a stack: for each candidate (layer, depth,
    material) the derivative of the merit with respect to the thickness
    of a needle of that material inserted there, per um. Returns a
    structured list of (derivative, layer, depth_um, material)."""
    lam, mats = _prepare(lam, materials)
    t = np.asarray(t, dtype=float)
    layers = np.asarray(layers, dtype=int)
    f = _evaluator(lam, mats, w, const, model, n_inc, n_sub)
    return _needles(f, t, layers, len(mats), float(dz))


def _clean(t, layers, t_min):
    """Drop layers thinner than t_min and merge equal neighbors."""
    keep = t >= t_min
    t, layers = t[keep], layers[keep]
    tt, ll = [], []
    for ti, mi in zip(t, layers):
        if ll and ll[-1] == mi:
            tt[-1] += ti
        else:
            tt.append(float(ti))
            ll.append(int(mi))
    return np.array(tt), np.array(ll, dtype=int)


def _refine(f, t, layers, t_max):
    from scipy.optimize import minimize

    def obj(x):
        J, g = f(x, layers)
        return -J, -g
    t = np.clip(t, 0.0, t_max)
    r = minimize(obj, t, jac=True, method="L-BFGS-B",
                 bounds=[(0.0, t_max)] * len(t),
                 options=dict(maxiter=500, ftol=1e-13, gtol=1e-10))
    J0 = f(t, layers)[0]
    if -r.fun >= J0:
        return np.asarray(r.x, dtype=float), float(-r.fun)
    return t, J0


def _insert(f, t, layers, i, z, m, J, t_min, t_max):
    """Insert a needle of material m at depth z of layer i, choose its
    thickness by a short search, refine, clean and refine again.
    Returns (t, layers, merit) if that raises the merit, else None."""
    tt = np.concatenate([t[:i], [z, 0.0, t[i] - z], t[i + 1:]])
    ll = np.concatenate([layers[:i], [layers[i], m, layers[i]],
                         layers[i + 1:]])
    best = (-np.inf, t_min)
    for h in t_min * 2.0 ** np.arange(0, 8):
        tt[i + 1] = h
        Jh = f(tt, ll)[0]
        if Jh > best[0]:
            best = (Jh, h)
    tt[i + 1] = best[1]
    tn, _ = _refine(f, tt, ll, t_max)
    tn, ln = _clean(tn, ll, t_min)
    tn, Jn = _refine(f, tn, ln, t_max)
    if Jn > J:
        return tn, ln, Jn
    return None


def needle_design(lam, materials, layers, t, w=None, const=None,
                  model=None, n_inc=1.0, n_sub=1.0, max_layers: int = 40,
                  max_iter: int = 60, t_min: float = 0.002,
                  dz: float = 0.002, tol: float = 1e-6,
                  t_max: float = 2.0, n_try: int = 5) -> NeedleResult:
    """Needle optimization of a stack built from fixed materials (module
    docstring).

    lam : wavelengths (um). materials : the indices of the deposition
        materials, each one number or one value per wavelength (real;
        absorption through `model.kext`, one (L,) array for all layers).
    layers, t : the starting design: the material of each layer
        (indices into `materials`) and its thickness (um). One layer is
        enough.
    w, const or model : the merit, as in `inverse_design` (maximized).
    max_layers : stop before the stack would exceed this many layers.
    t_min : layers thinner than this (um) after a refinement are
        removed.
    dz : spacing (um) of the depths at which needles are tried.
    tol : a needle must raise the merit faster than this per um.
    t_max : largest thickness of one layer (um).
    n_try : when the best needle does not raise the merit once the
        design is refined and cleaned, the next best are tried, up to
        this many in all.

    Returns a `NeedleResult`.
    """
    lam, mats = _prepare(lam, materials)
    layers = np.asarray(layers, dtype=int).ravel()
    t = np.asarray(t, dtype=float).ravel()
    if layers.shape != t.shape or layers.size < 1:
        raise ValueError("layers and t must have the same length (>= 1)")
    if np.any(layers < 0) or np.any(layers >= len(mats)):
        raise ValueError("layers must index into materials")
    if not np.all(np.isfinite(t)) or np.any(t < 0):
        raise ValueError("thicknesses must be finite and >= 0")
    for name, v in (("t_min", t_min), ("dz", dz), ("tol", tol),
                    ("t_max", t_max)):
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be finite and > 0")
    if int(max_layers) < 1 or int(max_iter) < 1 or int(n_try) < 1:
        raise ValueError("max_layers, max_iter and n_try must be >= 1")
    f = _evaluator(lam, mats, w, const, model, n_inc, n_sub)
    t, layers = _clean(t, layers, 0.0)
    t, J = _refine(f, t, layers, t_max)
    history = [J]
    n_needles = 0
    optimal = False
    best_d = np.nan
    for _ in range(int(max_iter)):
        cand = _needles(f, t, layers, len(mats), float(dz))
        cand.sort(key=lambda c: -c[0])
        best_d = float(cand[0][0])
        if best_d <= tol:
            optimal = True
            break
        if layers.size + 2 > int(max_layers):
            break
        step = None
        for d, i, z, m in cand[:n_try]:
            if d <= tol:
                break
            step = _insert(f, t, layers, i, z, m, J, t_min, t_max)
            if step is not None:
                break
        if step is None:
            # none of the best needles gains once refined and cleaned
            break
        t, layers, J = step
        history.append(J)
        n_needles += 1
    return NeedleResult(t=t, layers=layers, merit=float(J),
                        history=np.asarray(history), n_needles=n_needles,
                        needle_optimal=optimal, max_needle=best_d)
