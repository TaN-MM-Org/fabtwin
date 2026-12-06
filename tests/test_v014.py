"""Tests for 0.14.0: needle optimization (`needle_design`,
`needle_function`)."""
import numpy as np
import pytest

import fabtwin
from fabtwin import (DesignBox, LinearMerit, OpticalModel, inverse_design,
                     needle_design, needle_function)
from fabtwin.needle import _evaluator, _prepare

LAM = np.linspace(0.42, 0.68, 53)
W = np.full(LAM.size, 1.0 / LAM.size)          # mean transmittance
MATS = [2.35, 1.46]                            # high and low index
N_SUB = 1.52


def _f(model=None):
    lam, m = _prepare(LAM, MATS)
    if model is None:
        return _evaluator(lam, m, W, 0.0, None, 1.0, N_SUB)
    return _evaluator(lam, m, None, None, model, 1.0, N_SUB)


def test_needle_function_is_the_derivative():
    """Each value equals the derivative of the merit with respect to the
    thickness of a thin needle actually inserted there (one-sided
    differences, extrapolated to zero thickness)."""
    f = _f()
    t, lay = np.array([0.08, 0.05, 0.11]), np.array([1, 0, 1])
    vals = needle_function(LAM, MATS, t, lay, w=W, const=0.0, n_sub=N_SUB,
                           dz=0.01)
    assert len(vals) == 9 + 6 + 12           # depths per layer, 1 material
    for d, i, z, m in vals[::3]:
        tt = np.concatenate([t[:i], [z, 0.0, t[i] - z], t[i + 1:]])
        ll = np.concatenate([lay[:i], [lay[i], m, lay[i]], lay[i + 1:]])
        j0 = f(tt, ll)[0]
        h = 1e-5
        tt[i + 1] = h
        j1 = f(tt, ll)[0]
        tt[i + 1] = 2 * h
        j2 = f(tt, ll)[0]
        fd = (4 * j1 - j2 - 3 * j0) / (2 * h)
        assert abs(fd - d) < 1e-6 * max(1.0, abs(d))


def test_single_layer_closed_form():
    """One wavelength, a material of index sqrt(n_sub) offered: a layer
    of an odd number of quarter waves, t = (2k + 1) lam / (4 n), gives
    T = 1, and no needle can raise it."""
    n1 = np.sqrt(N_SUB)
    lam = np.array([0.55])
    r = needle_design(lam, [n1, 2.35], [0], [0.08], w=np.ones(1),
                      const=0.0, n_sub=N_SUB)
    assert r.layers.tolist() == [0]
    q = r.t[0] / (0.55 / (4 * n1))
    assert abs(q - round(q)) < 1e-5 and round(q) % 2 == 1
    assert abs(r.merit - 1.0) < 1e-12
    assert r.needle_optimal and r.n_needles == 0


def test_broadband_antireflection():
    """From one thick low-index layer, the needles build a 7-layer
    coating with a mean reflectance of 0.11 %, below the 2.9 % of the
    best single layer and below the best 7-layer design that the
    fixed-layer engine finds with the same layer order."""
    r = needle_design(LAM, MATS, [1], [0.4], w=W, const=0.0, n_sub=N_SUB,
                      dz=0.005)
    assert r.needle_optimal and r.n_needles >= 2
    assert np.all(np.diff(r.history) > 0)
    assert 1 - r.merit < 0.0012
    assert r.max_needle <= 1e-6
    # neighbors always differ in material, and no layer is below t_min
    assert np.all(r.layers[1:] != r.layers[:-1]) and np.all(r.t >= 0.002)
    one = needle_design(LAM, MATS, [1], [0.1], w=W, const=0.0,
                        n_sub=N_SUB)
    assert one.layers.size == 1 and 1 - one.merit > 0.025
    pat = r.layers
    box = DesignBox.thickness_only(pat.size, 0.002, 0.25,
                                   np.where(pat == 0, 2.35, 1.46))
    _, _, j_fixed, _ = inverse_design(LAM, np.ones(LAM.size), W, 0.0, box,
                                      n_sub=N_SUB, seed=0)
    assert r.merit > j_fixed


def test_model_path_agrees_and_runs_obliquely():
    f_lin = _f()
    f_mod = _f(OpticalModel(LinearMerit(W), conditions=((0.0, "s"),)))
    t, lay = np.array([0.09, 0.03, 0.12]), np.array([1, 0, 1])
    a, b = f_lin(t, lay), f_mod(t, lay)
    assert abs(a[0] - b[0]) < 1e-12 and np.allclose(a[1], b[1], atol=1e-10)
    model = OpticalModel(LinearMerit(W / 2),
                         conditions=((0.0, "u"), (np.radians(40), "u")))
    r = needle_design(LAM, MATS, [1], [0.4], model=model, n_sub=N_SUB,
                      dz=0.005, max_layers=9)
    assert r.layers.size <= 9 and np.all(np.diff(r.history) > 0)
    assert r.merit > needle_design(LAM, MATS, [1], [0.1], model=model,
                                   n_sub=N_SUB).merit


def test_refusals_and_exports():
    with pytest.raises(ValueError, match="two materials"):
        needle_design(LAM, [1.46], [0], [0.1], w=W, const=0.0)
    with pytest.raises(ValueError, match="index into"):
        needle_design(LAM, MATS, [2], [0.1], w=W, const=0.0)
    with pytest.raises(ValueError, match="same length"):
        needle_design(LAM, MATS, [0, 1], [0.1], w=W, const=0.0)
    with pytest.raises(ValueError, match="not both"):
        needle_design(LAM, MATS, [0], [0.1])
    with pytest.raises(ValueError, match="dz"):
        needle_design(LAM, MATS, [0], [0.1], w=W, const=0.0, dz=0.0)
    with pytest.raises(ValueError, match="positive real index"):
        needle_design(LAM, [2.35, -1.0], [0], [0.1], w=W, const=0.0)
    with pytest.raises(ValueError, match="kext"):
        needle_design(LAM, MATS, [0], [0.1], model=OpticalModel(
            LinearMerit(W), kext=np.zeros((1, LAM.size))))
    for name in ("needle_design", "needle_function", "NeedleResult"):
        assert name in fabtwin.__all__
    assert fabtwin.__version__ == "0.14.0"
