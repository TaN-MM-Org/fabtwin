# Examples

Each example below runs as written, and the output shown is what it
printed with fabtwin 0.13.0 (Python 3.13, NumPy 2.5, SciPy 1.18, JAX
0.12 on Linux). Examples 1 to 23 print exactly what they printed with
0.12.0; examples 24 and 25 are new. Example 26 is new in 0.14.0. Wavelength ranges, stacks, error sizes,
absorption and noise levels are
illustrative values chosen for the examples, not recommended designs.
The built-in materials and `PAPER_PROCESS` carry their own
literature references. All examples except example 8 need only the
core install; example 8 needs the `[twin]` extra. Each ran in under
20 seconds.

## 1. Transmittance of a stack, checked against textbook answers

```python
import numpy as np
import fabtwin as ft

lam0 = 0.550                          # design wavelength, um
lam = np.array([lam0])

# One layer on a substrate of index 4.0. The ideal anti-reflection
# coating has index sqrt(1.0 * 4.0) = 2.0 and is a quarter wave thick.
n_f = 2.0
t = np.array([lam0 / (4 * n_f)])      # 0.06875 um
R, T = ft.stack_rt(lam, t, np.array([[n_f]]), n_inc=1.0,
                   n_sub=np.array([4.0]))
print(f"quarter-wave coating: R = {R[0]:.12f}, T = {T[0]:.12f}")

# Six alternating quarter-wave layers (HL)^3 make a mirror
# (H = high index, L = low index).
nH, nL, ns = 2.1, 1.5, 1.46
n = np.array([nH, nL] * 3)
R, T = ft.stack_rt(lam, lam0 / (4 * n), n[:, None], 1.0,
                   np.array([ns]))
Y = (nH / nL) ** 6 * ns               # textbook closed form
print(f"(HL)^3 mirror: R = {R[0]:.6f}, closed form {((1 - Y) / (1 + Y)) ** 2:.6f}")
```

```
quarter-wave coating: R = 0.000000000000, T = 1.000000000000
(HL)^3 mirror: R = 0.694285, closed form 0.694285
```

`n_layers` is `(N,)` for indices that do not change with wavelength,
or `(N, L)` for one value per layer and wavelength. `transmittance`
and `reflectance` return `T` or `R` alone; oblique incidence is set
with `theta0_rad` and `pol`.

## 2. Exact design gradients from the hand-written adjoint

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.40, 0.80, 161)                # wavelengths, um
S = ft.dispersion_shape(lam, 0.550)               # Si3N4 shape, 1 at 0.55 um
nsub = ft.SIO2_MALITSON1965.n(lam)                # fused-silica substrate
w, c0 = ft.notch_weights(lam, 0.532, 0.015, 0.030)

rng = np.random.default_rng(0)
t = rng.uniform(0.020, 0.120, 20)                 # 20 thicknesses, um
n0 = rng.uniform(1.6, 2.4, 20)                    # 20 indices at 0.55 um

J, dJ_dt, dJ_dn = ft.merit_and_grad(lam, t, n0, S, w, c0, n_sub=nsub)

def merit(tt):
    T = ft.transmittance(lam, tt, n0[:, None] * S, 1.0, nsub)
    return float(ft.merit(T, w, c0))

h = 1e-7
e = np.zeros(20); e[4] = h
fd = (merit(t + e) - merit(t - e)) / (2 * h)
print(f"merit J = {J:.6f}")
print(f"dJ/dt_5: adjoint {dJ_dt[4]:.8f}, finite difference {fd:.8f}")
```

```
merit J = 0.484024
dJ/dt_5: adjoint 1.39661451, finite difference 1.39661451
```

`notch_weights(lam_um, center_um, half_um, guard_um)` blocks
`[center_um - half_um, center_um + half_um]` and passes everything
outside a further `guard_um` on each side; wavelengths in the guard do
not count. One call to `merit_and_grad` gives all 40 derivatives; the
finite difference above needs two full calculations per derivative.

## 3. From a nominal design to a robust one

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.45, 0.65, 41)                 # um
S = ft.dispersion_shape(lam, 0.550)
nsub = ft.SIO2_MALITSON1965.n(lam)
w, c0 = ft.notch_weights(lam, 0.532, 0.015, 0.030)  # block 532 nm
box = ft.DesignBox(8, 0.020, 0.120, 1.6, 2.4)     # 8 layers

# 1. Best nominal design (as if fabrication were perfect).
t, n0, J, _ = ft.inverse_design(lam, S, w, c0, box, n_probe=60,
                                n_seed=2, n_iter=30, n_sub=nsub, seed=0)
print(f"nominal merit: {J:.4f}")

# 2. Historical runs of a tool (here: the built-in reference process).
rng = np.random.default_rng(1)
rt, rn, ftd, fnd = ft.PAPER_PROCESS.trace_dataset(*box.sample(rng, 40), 2, rng)
twin = ft.GaussianTwin(ft.errors_from_traces(rt, rn, ftd, fnd))

# 3. Make the worst 10 % of fabricated outcomes as good as possible.
t_r, n_r, _ = ft.robustify(lam, t, n0, S, w, c0, twin, box, alpha=0.1,
                           K=32, steps=40, lr=3e-3, seed=0, n_sub=nsub)

# 4. Score both designs with 500 fresh runs of the reference process.
def score(tt, nn):
    r = np.random.default_rng(7)
    return ft.evaluate_under_process(
        lambda a, b, K: ft.PAPER_PROCESS.ensemble(a, b, K, r),
        tt, nn, lam, S, w, c0, K=500, n_sub=nsub, alpha=0.1)

for name, (tt, nn) in [("nominal", (t, n0)), ("robust", (t_r, n_r))]:
    s = score(tt, nn)
    print(f"{name:8s} mean {s['mean']:.4f}  CVaR(10 %) {s['CVaR']:.4f}")
```

```
nominal merit: 0.7704
nominal  mean 0.7335  CVaR(10 %) 0.6779
robust   mean 0.7583  CVaR(10 %) 0.7218
```

In this run the robust design keeps its worst 10 % of fabricated
devices better than the nominal design does (0.7218 against 0.6779),
when both are scored by the reference process rather than by the twin
that was used to robustify. That is one illustrative case, not a
guarantee: the tests check only that robustification raises the
CVaR under the twin it was given (see below).

`inverse_design` first scores `n_probe` random designs, then refines
the best `n_seed` of them by gradient ascent (Adam, a standard rule
for choosing the step sizes; each step is pulled back inside the
box). `robustify` draws `K` fresh samples of fabrication errors from
the twin at each of `steps` steps and follows the exact gradient of
their CVaR (or of mean minus `beta` times standard deviation with
`mean_variance=True`). Short runs are used here to keep the example
fast; the defaults are `K=128`, `steps=150`.

## 4. Your own run logs: the trace file

```python
import os, tempfile
import numpy as np
import fabtwin as ft

rng = np.random.default_rng(0)
box = ft.DesignBox(4, 0.040, 0.120, 1.7, 2.1)
rt, rn, ftd, fnd = ft.PAPER_PROCESS.trace_dataset(*box.sample(rng, 3), 2, rng)

path = os.path.join(tempfile.mkdtemp(), "fab_traces.csv")
ft.save_traces_csv(path, rt, rn, ftd, fnd)
print(open(path).readline().strip())              # the header

rt, rn, ftd, fnd = ft.load_traces_csv(path)
ftd[2, 1] *= 1000.0                               # a value typed in nm, not um
report = ft.validate_traces(rt, rn, ftd, fnd)
print(report["n_runs"], "runs,", report["n_layers"], "layers")
for run, layer, kind, value in report["flags"]:
    print(f"flag: run index {run}, layer index {layer}, {kind} = {value:.1f}")
```

```
run,layer,t_recipe_um,n_recipe,t_fab_um,n_fab
6 runs, 4 layers
flag: run index 2, layer index 1, rel_t = 1041.1
```

The file has one row per run and layer: thicknesses in micrometers,
indices at the reference wavelength, and layers numbered 1 to `N`
with no gaps in every run. `validate_traces` raises on structural
problems (wrong shapes, non-finite values, non-positive thicknesses)
but only **flags** implausible values (a relative thickness error or
an index error larger than 0.5 in size, by default; both limits are
keyword arguments). It
does not drop them: unusual runs are exactly what a twin should learn
from, so the decision is yours. Flag indices count from 0.

If your tool logs thickness but not index, write `n_fab = n_recipe`;
the fitted twin then has almost no index errors (the test asserts
below 1e-3), and `DesignBox.thickness_only` freezes the indices during
design.

To judge a twin on real data, fit it on part of the runs and score it
on the rest with `twin_fidelity_report`: it compares means,
covariances and correlations of the error vectors, and the mean,
lower percentile, CVaR and Wasserstein distance (W1) of the merit
distributions the two sets of errors produce on a set of designs,
through the exact optics. W1 measures how far apart two sets of
values are as a whole: roughly, the average distance each value must
be moved to turn one set into the other (0 when they are identical).

## 5. Thickness errors from one measured spectrum

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.40, 0.80, 201)
S = ft.dispersion_shape(lam, 0.550)
nsub = ft.SIO2_MALITSON1965.n(lam)
recipe_t = np.random.default_rng(1).uniform(0.050, 0.120, 6)     # um
n0 = np.array([1.46, 2.0, 1.46, 2.0, 1.46, 2.0])

# Pretend the tool made these relative thickness errors, and all we
# have is the measured transmittance, with 0.2 % measurement noise.
x_true = np.array([0.015, -0.022, 0.030, -0.011, 0.006, -0.028])
T, _, _ = ft.transmittance_and_grads(lam, recipe_t * (1 + x_true), n0, S,
                                     n_sub=nsub)
T_meas = np.clip(T + np.random.default_rng(7).normal(0, 2e-3, lam.size), 0, 1)

rec = ft.errors_from_spectrum(lam, T_meas, recipe_t, n0, S, n_sub=nsub,
                              sigma_T=2e-3)
for i in range(6):
    print(f"layer {i + 1}: true {x_true[i]:+.4f}  "
          f"recovered {rec.dt_over_t[i]:+.4f} +/- {rec.sigma[i]:.4f}")
print(f"chi2 {rec.chi2:.1f} for {rec.dof} degrees of freedom")

# Two touching layers of the same index: only their total thickness shows.
t3, n3 = np.array([0.080, 0.060, 0.100]), np.array([2.0, 2.0, 1.46])
T3, _, _ = ft.transmittance_and_grads(lam, t3, n3, S, n_sub=nsub)
try:
    ft.errors_from_spectrum(lam, T3, t3, n3, S, n_sub=nsub)
except ValueError as err:
    print("refused:", str(err).split(":")[0])
```

```
layer 1: true +0.0150  recovered +0.0217 +/- 0.0027
layer 2: true -0.0220  recovered -0.0204 +/- 0.0012
layer 3: true +0.0300  recovered -0.0182 +/- 0.0206
layer 4: true -0.0110  recovered -0.0107 +/- 0.0004
layer 5: true +0.0060  recovered +0.0412 +/- 0.0155
layer 6: true -0.0280  recovered -0.0350 +/- 0.0036
chi2 146.0 for 195 degrees of freedom
refused: non-unique recovery
```

This is the same case as one of the tests. `chi2` is the sum of the
squared misfits, each divided by the stated noise level; when the fit
is good and the noise level is right it is close to the number of
degrees of freedom (here, wavelengths minus layers). The uncertainties
matter:
layers 3 and 5 are poorly determined by this spectrum (their `+/-` is
large), and the recovered values there are far from the truth; the
well-determined layers are close. `errors_from_spectrum` fits
thickness errors only, holding the indices at the recipe values. It
tries `n_starts` starting points (8 by default) and refuses when
different error vectors fit the spectrum equally well, when some
combination of layers has no effect on the spectrum, or when there
are fewer wavelengths than layers.

## 6. Planning the calibration runs

```python
import numpy as np
import fabtwin as ft

box = ft.DesignBox(6, 0.04, 0.16, 1.7, 2.1)
rec_t, rec_n = ft.design_recipes(box, n_recipes=4, seed=0)
print("first recipe, thicknesses (um):", np.round(rec_t[0], 3))

# A pilot of 64 runs of one recipe (here from the reference process).
rng = np.random.default_rng(5)
rt, rn, ftd, fnd = ft.PAPER_PROCESS.trace_dataset(
    [np.full(6, 0.08)], [np.full(6, 1.9)], 64, rng)
pilot = ft.errors_from_traces(rt, rn, ftd, fnd)
M, se = ft.runs_for_twin_mean(0.004, pilot)
print(f"runs needed for a standard error of 0.004: {M} "
      f"(largest predicted standard error {se.max():.5f})")
```

```
first recipe, thicknesses (um): [0.087 0.087 0.084 0.1   0.125 0.093]
runs needed for a standard error of 0.004: 102 (largest predicted standard error 0.00399)
```

`design_recipes` spreads recipes over the box: it draws 512 candidate
recipes, starts from the one nearest their center, and then
repeatedly adds the candidate farthest from all recipes chosen so far
(a greedy "maximin" rule; Johnson, Moore and Ylvisaker, J. Statist.
Plann. Inference 26, 131 (1990)). Distances are measured after
scaling each range to 0..1, and frozen parameters do not count. It is
a sensible rule of thumb, not a proof of the best possible choice.
`runs_for_twin_mean` uses the standard result that the standard error
of a mean after `M` independent runs is `sqrt(variance / M)`, with the
variances estimated from a pilot of at least 8 runs, and returns the
smallest `M` that meets the target for every component.

## 7. An error band that does not trust the twin

```python
import numpy as np
import fabtwin as ft

rng = np.random.default_rng(23)
t0, n0 = np.full(4, 0.08), np.full(4, 1.9)

# 60 held-out runs; the "prediction" is simply their mean error vector.
rt, rn, ftd, fnd = ft.PAPER_PROCESS.trace_dataset([t0], [n0], 60, rng)
x = ft.errors_from_traces(rt, rn, ftd, fnd)
pred = x.mean(axis=0)
scores = np.max(np.abs(x - pred), axis=1)          # worst component per run

q = ft.conformal_quantile(scores, alpha=0.1)       # 90 % level
lo, hi = ft.conformal_interval(pred, q)
print(f"q = {q:.4f}; guaranteed coverage "
      f"{ft.conformal_coverage_exact(60, 0.1):.4f} (for continuous scores)")

# Check on 400 fresh runs.
rt, rn, ftd, fnd = ft.PAPER_PROCESS.trace_dataset([t0], [n0], 400, rng)
x_new = ft.errors_from_traces(rt, rn, ftd, fnd)
inside = np.all((x_new >= lo) & (x_new <= hi), axis=1)
print(f"fresh runs inside the interval: {inside.mean():.3f}")

try:
    ft.conformal_quantile(scores[:5], alpha=0.1)
except ValueError as err:
    print("refused:", err)
```

```
q = 0.0872; guaranteed coverage 0.9016 (for continuous scores)
fresh runs inside the interval: 0.907
refused: 5 held-out scores cannot certify level 0.9: the required rank 6 exceeds n. Hold out at least 9 runs, or lower the confidence
```

`conformal_quantile` returns the `ceil((n + 1)(1 - alpha))`-th smallest
of the `n` held-out scores. The split-conformal theorem (Vovk,
Gammerman and Shafer (2005); Lei et al., J. Am. Stat. Assoc. 113,
1094 (2018); Angelopoulos and Bates, arXiv:2107.07511) says a new
exchangeable run then falls within `q` of its prediction with
probability at least `1 - alpha`; for continuous scores the exact
probability is `ceil((n + 1)(1 - alpha)) / (n + 1)`, which
`conformal_coverage_exact` returns. This holds on average over runs,
not for each recipe separately, and only while the process does not
change.

## 8. The JAX solver and the hand adjoint agree (needs `[twin]`)

```python
import numpy as np
import jax
import jax.numpy as jnp
import fabtwin as ft
from fabtwin import twin_jax as tj                 # needs fabtwin[twin]

lam = np.linspace(0.40, 0.80, 161)
S = ft.dispersion_shape(lam, 0.550)
nsub = ft.SIO2_MALITSON1965.n(lam)
w, c0 = ft.notch_weights(lam, 0.532, 0.015, 0.030)
rng = np.random.default_rng(1)
t, n0 = rng.uniform(0.020, 0.120, 12), rng.uniform(1.6, 2.4, 12)

g_jax = jax.grad(lambda tt, nn: tj.merit_jax(lam, tt, nn, S, w, c0,
                                             n_sub=jnp.asarray(nsub)),
                 argnums=(0, 1))(jnp.asarray(t), jnp.asarray(n0))
_, g_t, g_n = ft.merit_and_grad(lam, t, n0, S, w, c0, n_sub=nsub)
diff = max(np.abs(np.asarray(g_jax[0]) - g_t).max(),
           np.abs(np.asarray(g_jax[1]) - g_n).max())
print("JAX autodiff and hand adjoint agree to 1e-12:", diff < 1e-12)
```

```
JAX autodiff and hand adjoint agree to 1e-12: True
```

Two separate derivations of the same gradient (algebra by hand in
NumPy, automatic differentiation in JAX) give the same numbers. The
learned twin itself is used as: build a `FabTwinConfig`, normalize the
recipes with `norm_recipe`, train with `train_wgan` on the error
vectors, draw fabricated stacks with `sample_twin`, and robustify with
`robustify_gan`. Training takes 4000 steps by default and is not
shown here.

## 9. Materials: cited formulas and your own measured tables

```python
import numpy as np
import fabtwin as ft

print(f"Si3N4 at 0.532 um: n = {ft.SI3N4_LUKE2015.n(0.532):.4f}")
print(f"fused silica at 0.532 um: n = {ft.SIO2_MALITSON1965.n(0.532):.4f}")

# Your own measured table (these numbers are illustrative only).
film = ft.TabulatedMaterial(
    name="my SiNx film",
    lam_um=[0.40, 0.50, 0.60, 0.70, 0.80],
    n_table=[2.08, 2.04, 2.02, 2.01, 2.00],
    reference="ellipsometry run 17, lab notebook p. 42 (illustrative)")
print(f"table at 0.55 um: n = {film.n(0.55):.4f}")

try:
    film.n(0.90)                                  # outside the table
except ValueError as err:
    print("refused:", str(err).split(";")[0])
```

```
Si3N4 at 0.532 um: n = 2.0559
fused silica at 0.532 um: n = 1.4607
table at 0.55 um: n = 2.0283
refused: my SiNx film: wavelength outside the tabulated range [0.4, 0.8] um (ellipsometry run 17, lab notebook p. 42 (illustrative))
```

A table is interpolated with PCHIP, a piecewise cubic that does not
overshoot between measured points. The `reference` field is required.
A table may include an extinction column `k_table`; then `.n()`
refuses (the design path is lossless) and `.nk()` gives `n + i k` for
the forward optics.

## 10. Gradients at an angle, with absorption

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.45, 0.75, 7)
t = np.array([0.080, 0.110, 0.012])              # the last layer: a thin metal-like film
n = np.array([2.10, 1.46, 0.50 + 3.0j])          # n + i k; k > 0 absorbs
g = ft.stack_rta_and_grads(lam, t, n, n_inc=1.0, n_sub=1.52,
                           theta0_rad=np.deg2rad(45), pol="u")
print("R + T + A = 1:", np.allclose(g["R"] + g["T"] + g["A"], 1.0))
print("A at 0.60 um:", round(float(g["A"][3]), 4))

# check dT/dt of the absorbing layer against a finite difference
h = 1e-6
Tp = ft.stack_rta_and_grads(lam, t + [0, 0, h], n, 1.0, 1.52, np.deg2rad(45), "u")["T"]
Tm = ft.stack_rta_and_grads(lam, t - [0, 0, h], n, 1.0, 1.52, np.deg2rad(45), "u")["T"]
print("exact:", round(float(g["dT_dt"][2, 3]), 6),
      " finite difference:", round(float((Tp[3] - Tm[3]) / (2 * h)), 6))
```

```
R + T + A = 1: True
A at 0.60 um: 0.1015
exact: -23.888131  finite difference: -23.888131
```

`stack_rta_and_grads` gives `R`, `T`, `A = 1 - R - T` and their
exact derivatives with respect to every thickness, the real part of
every index and every extinction coefficient `k`, for any angle and
for s, p or unpolarized (`"u"`) light. It uses the same two-pass
adjoint idea as the original normal-incidence code; the tests check
it against finite differences, against the original code at normal
incidence, and against automatic differentiation of a separate JAX
implementation.

## 11. A specification instead of a linear merit

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.45, 0.70, 51)
shape = np.ones(lam.size)                        # dispersionless, for the example
stop = (lam >= 0.52) & (lam <= 0.545)            # block this band ...
pas = (lam <= 0.50) | (lam >= 0.565)             # ... and pass these
conds = ((0.0, "u"), (np.deg2rad(20), "u"))      # straight on and at 20 degrees
box = ft.DesignBox(20, 0.02, 0.20, 1.45, 2.30)

# 1) a linear notch merit, averaged over both angles, as a starting point
w, c = ft.notch_weights(lam, 0.5325, 0.0125, 0.02)
start = ft.OpticalModel(ft.LinearMerit(np.tile(w / 2, (2, 1)), c, "T"), conds)
t, n, _, _ = ft.inverse_design(lam, shape, None, None, box, n_probe=150,
                               n_seed=3, n_iter=150, n_sub=1.52, model=start)
# 2) then the specification itself, as a smooth margin
model = ft.OpticalModel(ft.SpecMarginMerit(stop, pas, leak_max=0.10,
                                           pass_min=0.85, sharpness=150.0),
                        conds)
t, n, J, _ = ft.adam_ascent(lam, t, n, shape, None, None, box, n_iter=150,
                            lr=2e-3, n_sub=1.52, model=model)
R, T, A = ft.model_spectra(model, lam, t, n, shape, 1.0, 1.52)
for (ang, pol), Tc in zip(model.conditions, T):
    print(f"{np.rad2deg(ang):4.0f} deg: max T in stop band {Tc[stop].max():.3f}, "
          f"mean T in pass bands {Tc[pas].mean():.3f}")
print(f"smooth margin J = {J:.4f}")
print("meets the spec at both angles:", bool(ft.pass_fail(T, stop, pas, 0.10, 0.85).all()))
```

```
   0 deg: max T in stop band 0.041, mean T in pass bands 0.903
  20 deg: max T in stop band 0.047, mean T in pass bands 0.910
smooth margin J = 0.0447
meets the spec at both angles: True
```

`SpecMarginMerit` scores the pass/fail specification of
`pass_fail` directly: the worst leakage in the stop band and the mean
transmission in the pass bands, at every angle in the model, combined
into one smooth number. It is built never to overstate the margin, so
`J > 0` guarantees the specification is met (the tests check this on
3000 random spectra). `TargetMerit` (distance to a target spectrum),
`LinearMerit` on `R`, `T` or `A`, and `FunctionMerit` (your own
function and its derivatives) work the same way. Here a linear notch
merit gives the starting point and the specification margin finishes
the design. (Up to 0.10.1, `notch_weights` left the grid point 0.545
out of the stop band, because `0.5325 + 0.0125` is
`0.5449999999999999` in binary floating point; the mask `stop` above
includes it. Since 0.11.0 both agree, and the first line printed
0.042 and `J = 0.0446` before.)

## 12. Robust design: an unbiased gradient, and an uncertain twin

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.45, 0.65, 61)
S = ft.dispersion_shape(lam, 0.55)
w, c = ft.notch_weights(lam, 0.532, 0.012, 0.02)
box = ft.DesignBox(10, 0.03, 0.15, 1.7, 2.3)
t, n, J, _ = ft.inverse_design(lam, S, w, c, box, n_probe=120, n_seed=3,
                               n_iter=40, n_sub=1.46)

rng = np.random.default_rng(3)
rec_t, rec_n = ft.design_recipes(box, 12)
x = ft.errors_from_traces(*ft.PAPER_PROCESS.trace_dataset(rec_t, rec_n, 10, rng))

def fab_cvar(tt, nn):        # judged by 600 fresh runs of the reference process
    s = lambda a, b, K: ft.PAPER_PROCESS.ensemble(a, b, K, np.random.default_rng(99))
    return ft.evaluate_under_process(s, tt, nn, lam, S, w, c, 600, n_sub=1.46,
                                     alpha=0.1)["CVaR"]

print(f"nominal design:            CVaR10 = {fab_cvar(t, n):.4f}")
for label, twin, est in (("sorted worst draws", ft.GaussianTwin(x), "sort"),
                         ("Rockafellar-Uryasev", ft.GaussianTwin(x), "ru"),
                         ("RU + twin ensemble", ft.TwinEnsemble(x, n_members=16), "ru")):
    tr, nr, _ = ft.robustify(lam, t, n, S, w, c, twin, box, alpha=0.1, K=64,
                             steps=80, n_sub=1.46, estimator=est)
    print(f"{label:26s} CVaR10 = {fab_cvar(tr, nr):.4f}")
```

```
nominal design:            CVaR10 = 0.6165
sorted worst draws         CVaR10 = 0.6801
Rockafellar-Uryasev        CVaR10 = 0.6710
RU + twin ensemble         CVaR10 = 0.6723
```

`estimator="ru"` ascends the Rockafellar-Uryasev form of CVaR,
`tau - mean((tau - J)_+) / alpha`, maximized over the threshold `tau`
together with the design. Its minibatch gradient is unbiased at any
`K` for that objective at the current `tau`, and that objective is
the CVaR when `tau` is the `alpha` quantile, which the ascent tracks.
The paper's estimator (`"sort"`, the default) averages the worst draws
and is biased at small `K` (the tests show both facts). `TwinEnsemble` refits the
Gaussian twin on bootstrap resamples of the runs, so the design also
allows for what a limited number of runs cannot pin down about the
machine. In this example all three raise the CVaR of the fabricated
merit by a similar amount; the unbiased gradient is a guarantee about
the method, not a promise of a better design every time.

## 13. Has the machine drifted? Is this run unusual?

```python
import dataclasses
import numpy as np
import fabtwin as ft

t = np.array([0.07, 0.09, 0.06, 0.11])
n = np.array([2.1, 1.6, 2.1, 1.6])

def runs(process, K, seed):
    tf, nf = process.ensemble(t, n, K, np.random.default_rng(seed))
    return ft.errors_from_traces(np.tile(t, (K, 1)), np.tile(n, (K, 1)), tf, nf)

old = runs(ft.PAPER_PROCESS, 40, 1)
same = runs(ft.PAPER_PROCESS, 40, 2)
drifted = runs(dataclasses.replace(ft.PAPER_PROCESS, beta_t=0.04), 40, 3)
print("same machine:   p =", ft.drift_test(old, same, n_perm=499)["p_value"])
print("rate bias 2->4%: p =", ft.drift_test(old, drifted, n_perm=499)["p_value"])

# Is this one run unlike anything logged?
x = runs(ft.PAPER_PROCESS, 600, 4)
odd = x[:1].copy()
odd[0, 0] += 0.2                           # a 20 % error on layer 1
print("ordinary run p =", ft.novelty_pvalues(x[:300], x[300:599], x[599:])[0].round(3),
      "| unusual run p =", ft.novelty_pvalues(x[:300], x[300:599], odd)[0].round(4))

# Error bands that keep their long-run miss rate while the machine drifts
rng = np.random.default_rng(5)
aci = ft.AdaptiveConformal(np.abs(rng.normal(size=100)), alpha=0.1, gamma=0.01)
q_fixed = ft.conformal_quantile(np.abs(rng.normal(size=100)), 0.1)
miss_fixed = 0
for k in range(3000):
    s = abs(rng.normal(0, 1.0 + 2.0 * (k > 1000) + 0.002 * k))   # a jump, then a ramp
    miss_fixed += s > q_fixed
    aci.update(s)
print(f"fixed band misses {miss_fixed / 3000:.3f} of runs; adaptive band "
      f"{aci.miss_rate():.3f} (target 0.100, guaranteed within {aci.bound():.3f})")
```

```
same machine:   p = 0.534
rate bias 2->4%: p = 0.002
ordinary run p = 0.88 | unusual run p = 0.0033
fixed band misses 0.634 of runs; adaptive band 0.100 (target 0.100, guaranteed within 0.030)
```

`drift_test` compares the error vectors of old and new runs with a
permutation test of the energy distance; a small p-value says the
machine has changed and the twin needs refitting (a large one does
not prove nothing changed). `novelty_pvalues` gives each new run a
conformal p-value: for runs like the logged ones,
`P(p <= u) <= u` on average over runs and calibration sets (any one
calibration set can be somewhat off), and a run unlike anything
logged gets a small one.
`AdaptiveConformal` keeps adjusting its level so that the long-run
share of missed runs stays at `alpha` even when the process drifts
(Gibbs and Candes, NeurIPS 2021), with a bound that holds for any
sequence of runs. A band fixed at the start fails badly once the
process changes.

## 14. Thickness and index errors together, from several angles

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.40, 0.90, 121)
S = ft.dispersion_shape(lam, 0.55)
t0 = np.array([0.070, 0.095, 0.060, 0.110, 0.080])    # recipe (um)
n0 = np.array([2.2, 1.5, 2.2, 1.5, 2.2])
xt = np.array([0.03, -0.02, 0.015, 0.01, -0.025])      # what the tool did (unknown)
dn = np.array([0.02, -0.015, 0.01, 0.0, -0.02])
rng = np.random.default_rng(1)

def measure(angle_deg, pol):                           # 0.2 % measurement noise
    g = ft.stack_rta_and_grads(lam, t0 * (1 + xt), (n0 + dn)[:, None] * S, 1.0,
                               1.46, np.deg2rad(angle_deg), pol)
    return ft.Measurement(np.deg2rad(angle_deg), pol, "T",
                          np.clip(g["T"] + rng.normal(0, 0.002, lam.size), 0, 1), 0.002)

try:
    ft.errors_from_spectra(lam, [measure(0, "s")], t0, n0, S, fit_index=True,
                           n_sub=1.46, n_starts=4)
except ValueError as err:
    print("one normal spectrum -> refused:", str(err)[:60], "...")

ms = [measure(0, "s")] + [measure(a, p) for a in (45, 60) for p in "sp"]
r = ft.errors_from_spectra(lam, ms, t0, n0, S, fit_index=True, n_sub=1.46, n_boot=30)
print("thickness error found:", np.round(r.dt_over_t, 4), "+/-", np.round(r.sigma_t, 4))
print("thickness error true: ", xt)
print("index error found:    ", np.round(r.dn, 4), "+/-", np.round(r.sigma_n, 4))
print("index error true:     ", dn)
print("bootstrap spread of the index errors:", np.round(r.boot_sigma_n, 4))
```

```
one normal spectrum -> refused: non-unique recovery: distinct error vectors reproduce the me ...
thickness error found: [ 0.0243 -0.0179  0.0179  0.0088 -0.0224] +/- [0.0037 0.003  0.0043 0.0029 0.0024]
thickness error true:  [ 0.03  -0.02   0.015  0.01  -0.025]
index error found:     [ 0.0239 -0.012   0.0077 -0.0025 -0.0223] +/- [0.0025 0.0022 0.0018 0.0018 0.0021]
index error true:      [ 0.02  -0.015  0.01   0.    -0.02 ]
bootstrap spread of the index errors: [0.0022 0.002  0.0015 0.0015 0.0018]
```

From one normal-incidence spectrum, thickness and index errors
cannot be told apart (here two different error vectors fit equally
well, and the function refuses). Spectra at 45 and 60 degrees in both
polarizations add enough independent information: every recovered
error lies within a few error bars of the truth. The function keeps
all the refusals of `errors_from_spectrum` and decides from the data,
case by case, whether the indices are determined. `n_boot` repeats the
fit on synthetic noisy copies (a parametric bootstrap) as a check on
the linear error bars.

## 15. Correcting a run halfway

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.45, 0.65, 61)
S = ft.dispersion_shape(lam, 0.55)
w, c = ft.notch_weights(lam, 0.532, 0.012, 0.02)
box = ft.DesignBox(10, 0.03, 0.15, 1.7, 2.3)
t, n, J, _ = ft.inverse_design(lam, S, w, c, box, n_probe=120, n_seed=3,
                               n_iter=40, n_sub=1.46)
merit = lambda tt, nn: float(ft.merit(ft.transmittance(lam, tt, nn[:, None] * S,
                                                       1.0, 1.46), w, c))
rng = np.random.default_rng(7)
m = 5            # the 5 layers on the substrate side are deposited and measured
done, rest = slice(10 - m, 10), slice(0, 10 - m)
gains = []
for run in range(10):
    tf, nf = ft.PAPER_PROCESS.corrupt(t, n, rng)  # what the machine does
    fix = ft.reoptimize_remaining(lam, t, n, S, w, c, m, tf[done], nf[done], box,
                                  n_sub=1.46)
    # the remaining layers suffer the same errors, corrected or not
    t2, n2 = fix["t"].copy(), fix["n"].copy()
    t2[rest] *= tf[rest] / t[rest]
    n2[rest] += nf[rest] - n[rest]
    gains.append(merit(t2, n2) - merit(tf, nf))
print("merit gained by correcting after 5 of 10 layers:", np.round(gains, 3))
print(f"mean gain {np.mean(gains):.3f}")
```

```
merit gained by correcting after 5 of 10 layers: [ 0.016  0.028  0.021  0.008  0.015  0.014  0.016  0.017  0.004 -0.001]
mean gain 0.014
```

After the 5 layers next to the substrate (grown first) are deposited
and measured, `reoptimize_remaining` re-designs the other 5 to make
up for the errors already made. Each corrected run is compared with
the same run left alone, with the remaining layers given the same
errors: 9 of the 10 runs gain, one loses slightly, and the mean gain
is 0.014. Layer 0 of a fabtwin stack is the one next to the incidence
medium; `first="incidence"` treats layer 0 as grown first instead.
With `twin=` the remaining layers are instead made robust to what the
machine will still do, after conditioning the twin on the errors
already measured (`GaussianTwin.conditional`). This is a simple
re-optimization rule, not the paper's Stage 3.

## 16. A better-spread calibration design

```python
import fabtwin as ft

box = ft.DesignBox(3, 0.03, 0.15, 1.7, 2.3)
greedy = ft.design_recipes(box, 6)
refined = ft.design_recipes(box, 6, refine=True)
print(f"smallest distance between recipes: greedy {ft.maximin_distance(box, *greedy):.3f}, "
      f"refined {ft.maximin_distance(box, *refined):.3f}")
```

```
smallest distance between recipes: greedy 1.019, refined 1.283
```

`refine=True` improves the greedy recipe choice by swapping recipes
for candidates while that increases the smallest distance between any
two recipes. It is never worse than the greedy choice, and here it is
26 % better, but it is still a local search, not a proven optimum.

## 17. A measured glass plate: the back face counts

```python
import warnings
import numpy as np
import fabtwin as ft

lam = np.linspace(0.40, 0.80, 121)
S = ft.dispersion_shape(lam, 0.550)
nsub = ft.SIO2_MALITSON1965.n(lam)                    # a fused-silica plate
t0 = np.array([0.070, 0.095, 0.060, 0.110, 0.080])    # recipe (um)
n0 = np.array([2.2, 1.5, 2.2, 1.5, 2.2])
xt = np.array([0.03, -0.02, 0.015, 0.01, -0.025])     # what the tool did (unknown)

# A spectrophotometer measures the whole plate: the light also meets the
# uncoated back face, with air behind it (n_exit=1.0).
bare = ft.transmittance(lam, [], np.zeros((0, lam.size)), 1.0, nsub, n_exit=1.0)
print(f"bare plate at {lam[60]:.2f} um: T = {bare[60]:.4f}, "
      f"closed form 2n/(n^2+1) = {2 * nsub[60] / (nsub[60] ** 2 + 1):.4f}")
T = ft.transmittance(lam, t0 * (1 + xt), n0[:, None] * S, 1.0, nsub, n_exit=1.0)
T_meas = np.clip(T + np.random.default_rng(7).normal(0, 2e-3, lam.size), 0, 1)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    rec = ft.errors_from_spectrum(lam, T_meas, t0, n0, S, n_sub=nsub, sigma_T=2e-3)
print("back face ignored: ", np.round(rec.dt_over_t, 4), f"chi2 p = {rec.chi2_pvalue:.0e}")
print("  warning:", str(caught[0].message).split(":")[0])
rec = ft.errors_from_spectrum(lam, T_meas, t0, n0, S, n_sub=nsub, sigma_T=2e-3,
                              n_exit=1.0)
print("back face included:", np.round(rec.dt_over_t, 4), f"chi2 p = {rec.chi2_pvalue:.2f}")
print("  +/-              ", np.round(rec.sigma, 4))
print("true:              ", xt)
```

```
bare plate at 0.60 um: T = 0.9329, closed form 2n/(n^2+1) = 0.9329
back face ignored:  [-0.0735  0.0284  0.1211 -0.0842  0.0312] chi2 p = 4e-31
  warning: chi2 = 388.3 for 116 degrees of freedom (p = 4.48e-31)
back face included: [ 0.0374 -0.0432  0.0417 -0.0018 -0.0195] chi2 p = 0.99
  +/-               [0.0091 0.0238 0.0259 0.0105 0.0036]
true:               [ 0.03  -0.02   0.015  0.01  -0.025]
```

A coated plate in a spectrophotometer is not the infinitely thick
substrate of examples 1 to 16: light also reflects off the plate's
uncoated back face (about 3.5 % for fused silica in air) and bounces
back and forth between it and the coating. `n_exit=1.0` (the index of
the air behind the plate) adds these bounces, in power, to `R` and `T`;
the bare plate then gives the textbook `2n/(n^2+1)`. Fitting such a
spectrum without `n_exit` asks the layers to explain the back-face
loss: the answer is wrong (layer 1 comes out at -0.07 instead of
+0.03), and since the noise level is given, the chi-square check (new
in 0.8.0, `chi2_pvalue`) flags it with a warning. With `n_exit` the
fit is consistent with the noise and every error lies within 1.6
of its error bars of the truth (layers 2 and 3 are poorly
determined by this one spectrum, as their `+/-` says). `n_exit` works
the same way in `stack_rt`, `transmittance`, `reflectance`,
`stack_rta_and_grads` (with exact derivatives),
`errors_from_spectra` and `OpticalModel`, so designs, robust designs
and scores can be made for the whole plate too. The incidence and
exit media must be non-absorbing; a substrate that absorbs needs its
thickness (example 23).

The recovery functions also flag an error that sits on the edge of
the search box (`at_bound`, with a warning): such a value was stopped
by the box, not fitted.

## 18. How sure are these numbers?

```python
import numpy as np
import fabtwin as ft

# the two designs of example 3
lam = np.linspace(0.45, 0.65, 41)
S = ft.dispersion_shape(lam, 0.550)
nsub = ft.SIO2_MALITSON1965.n(lam)
w, c0 = ft.notch_weights(lam, 0.532, 0.015, 0.030)
box = ft.DesignBox(8, 0.020, 0.120, 1.6, 2.4)
t, n0, J, _ = ft.inverse_design(lam, S, w, c0, box, n_probe=60,
                                n_seed=2, n_iter=30, n_sub=nsub, seed=0)
rng = np.random.default_rng(1)
rt, rn, ftd, fnd = ft.PAPER_PROCESS.trace_dataset(*box.sample(rng, 40), 2, rng)
twin = ft.GaussianTwin(ft.errors_from_traces(rt, rn, ftd, fnd))
t_r, n_r, _ = ft.robustify(lam, t, n0, S, w, c0, twin, box, alpha=0.1,
                           K=32, steps=40, lr=3e-3, seed=0, n_sub=nsub)

# 500 runs of the reference process, the SAME random draws for both
# designs (same seed), so the comparison is paired
def runs(tt, nn):
    return ft.PAPER_PROCESS.ensemble(tt, nn, 500, np.random.default_rng(7))

J = {}
stop = (lam >= 0.517) & (lam <= 0.547)
pas = (lam <= 0.487) | (lam >= 0.577)
for name, (tt, nn) in [("nominal", (t, n0)), ("robust", (t_r, n_r))]:
    tf, nf = runs(tt, nn)
    T = np.array([ft.transmittance(lam, tf[k], nf[k][:, None] * S, 1.0, nsub)
                  for k in range(500)])
    J[name] = ft.merit(T, w, c0)
    ci = ft.cvar_interval(J[name], 0.1)
    y = ft.yield_interval(ft.pass_fail(T, stop, pas, leak_max=0.3, pass_min=0.8))
    print(f"{name:8s} CVaR(10 %) {ci['CVaR']:.4f} +/- {ci['se']:.4f}   "
          f"yield {y['yield']:.3f} (95 % interval {y['lo']:.3f} to {y['hi']:.3f})")

d = ft.cvar_difference(J["robust"], J["nominal"], 0.1)
u = ft.cvar_difference(J["robust"], J["nominal"], 0.1, paired=False)
print(f"robust - nominal: {d['difference']:.4f}, 95 % interval "
      f"{d['lo']:.4f} to {d['hi']:.4f} (se {d['se']:.4f}; unpaired se {u['se']:.4f})")
```

```
nominal  CVaR(10 %) 0.6779 +/- 0.0036   yield 0.014 (95 % interval 0.006 to 0.029)
robust   CVaR(10 %) 0.7218 +/- 0.0026   yield 0.208 (95 % interval 0.173 to 0.246)
robust - nominal: 0.0439, 95 % interval 0.0381 to 0.0498 (se 0.0030; unpaired se 0.0045)
```

The CVaR values are those of example 3, now with their Monte-Carlo
standard errors. `cvar_interval` computes the standard error of a CVaR
estimate from the draws themselves; `cvar_difference` does the same
for the difference between two designs. Because both designs here were
scored on the same random draws (same seed, same number of runs), the
paired standard error (0.0030) is smaller than the one that ignores
the pairing (0.0045), and the improvement of the robust design is well
outside the Monte-Carlo noise. `yield_interval` gives the exact
(Clopper-Pearson) confidence interval of a pass fraction; the
specification here (`leak_max=0.3`, `pass_min=0.8`) is an illustrative
choice. These intervals cover only the randomness of the draws: a
twin or process model that is wrong about the machine stays wrong
however many draws are taken.

## 19. Reading a spectrophotometer export

```python
import os, tempfile
import numpy as np
import fabtwin as ft

# A stand-in for an instrument export: the coated plate of example 17,
# scanned from 800 to 400 nm, written as %T with 0.2 % noise.
lam_nm = np.arange(800.0, 399.0, -2.0)
lam = lam_nm / 1000
t0 = np.array([0.070, 0.095, 0.060, 0.110, 0.080])    # recipe (um)
n0 = np.array([2.2, 1.5, 2.2, 1.5, 2.2])
xt = np.array([0.03, -0.02, 0.015, 0.01, -0.025])     # what the tool did (unknown)
T = ft.transmittance(lam, t0 * (1 + xt), n0[:, None] * ft.dispersion_shape(lam, 0.550),
                     1.0, ft.SIO2_MALITSON1965.n(lam), n_exit=1.0)
T += np.random.default_rng(7).normal(0, 2e-3, lam.size)
path = os.path.join(tempfile.mkdtemp(), "plate_17.csv")
with open(path, "w") as fh:
    fh.write("Plate 17,,\nWavelength (nm),%T,\n")
    fh.writelines(f"{a:.1f},{100 * b:.3f},\n" for a, b in zip(lam_nm, T))
    fh.write("\nCollection Time: 10/10/2026 10:15:00\n")

# Read it: the units are stated, never guessed.
lam_m, T_m = ft.load_spectrum_csv(path, wavelength_unit="nm", value_unit="percent")
print(f"{lam_m.size} points from {lam_m[0]:.3f} to {lam_m[-1]:.3f} um, "
      f"T from {T_m.min():.4f} to {T_m.max():.4f}")
S = ft.dispersion_shape(lam_m, 0.550)
nsub = ft.SIO2_MALITSON1965.n(lam_m)
rec = ft.errors_from_spectrum(lam_m, T_m, t0, n0, S, n_sub=nsub, sigma_T=2e-3,
                              n_exit=1.0)
print("recovered:", np.round(rec.dt_over_t, 4),
      f"(chi2 {rec.chi2:.1f} for {rec.dof} degrees of freedom)")
print("  +/-     ", np.round(rec.sigma, 4))
print("true:     ", xt)

try:
    ft.load_spectrum_csv(path, wavelength_unit="um", value_unit="percent")
except ValueError as err:
    print("refused:", err)
```

```
201 points from 0.400 to 0.800 um, T from 0.2372 to 0.9353
recovered: [ 0.0086  0.0199 -0.0122  0.0121 -0.0218] (chi2 147.6 for 196 degrees of freedom)
  +/-      [0.0206 0.0371 0.0246 0.0023 0.0027]
true:      [ 0.03  -0.02   0.015  0.01  -0.025]
refused: wavelengths from 400 um: are they in nanometers (wavelength_unit='nm')?
```

`load_spectrum_csv` reads the text table a spectrophotometer exports:
one wavelength per row, then one or more measured columns (`column=`
picks one; 1, the first, by default). It skips the header lines
before the numbers and anything after the first blank or non-numeric
line, such as the metadata block some instruments add, and it reverses
a scan written from long to short wavelengths. It accepts commas,
semicolons, tabs or spaces between columns. The units are required
arguments, not guesses: `wavelength_unit` is `"nm"` or `"um"`, and
`value_unit` is `"percent"` or `"fraction"`. It returns wavelengths in
micrometers and values as fractions, exactly as measured. It refuses,
naming the line where there is one, what it cannot read reliably: repeated or
out-of-order wavelengths, rows with a different number of columns,
rows of numbers that resume after the data block was interrupted (a
damaged row), non-finite values, decimal commas, and units that
contradict the numbers (as above: wavelengths of 400 um are almost
certainly 400 nm). A file that uses the comma both between columns and
as the decimal mark cannot be told apart from one with more columns,
so check the result. Every recovered error here is within 1.2 of its
error bars of the truth; layers 1 to 3 are poorly determined by this
one spectrum, as in example 17, and example 20 shows how to plan a
measurement that does better.

## 20. Planning a measurement before making it

```python
import numpy as np
import fabtwin as ft

lam = np.linspace(0.40, 0.90, 121)
S = ft.dispersion_shape(lam, 0.55)
t0 = np.array([0.070, 0.095, 0.060, 0.110, 0.080])    # the recipe of example 14
n0 = np.array([2.2, 1.5, 2.2, 1.5, 2.2])

def planned(angle_deg, pol, quantity="T", noise=0.002):   # values: not measured yet
    return ft.Measurement(np.deg2rad(angle_deg), pol, quantity, None, noise)

plans = {"T at 0 deg": [planned(0, "s")],
         "T and R at 0 deg": [planned(0, "s"), planned(0, "s", "R")],
         "T at 0, 45 and 60 deg": [planned(0, "s")]
                                  + [planned(a, p) for a in (45, 60) for p in "sp"]}
for name, ms in plans.items():
    p = ft.recovery_precision(lam, ms, t0, n0, S, fit_index=True, n_sub=1.46)
    worst = np.abs(p.correlation - np.eye(p.n_unknowns)).max()
    print(f"{name}: index errors +/- {np.round(p.sigma_n, 4)}, "
          f"largest correlation {worst:.4f}")

# Two touching layers of the same index: refused before any tool time is spent
try:
    ft.recovery_precision(lam, plans["T at 0, 45 and 60 deg"], [0.08, 0.06, 0.10],
                          [2.2, 2.2, 1.5], S, n_sub=1.46)
except ValueError as err:
    print("refused:", str(err).split("): ")[1].split(" barely")[0])
```

```
T at 0 deg: index errors +/- [2.1639 2.2854 2.0391 0.1103 1.1027], largest correlation 1.0000
T and R at 0 deg: index errors +/- [1.5301 1.6161 1.4419 0.078  0.7797], largest correlation 1.0000
T at 0, 45 and 60 deg: index errors +/- [0.0024 0.002  0.0018 0.0017 0.0019], largest correlation 0.9498
refused: the combination +0.80 (layer 2 thickness error) -0.60 (layer 1 thickness error)
```

`recovery_precision` takes the recipe and a list of planned
measurements (`Measurement` with `values=None` and the expected noise
level as `sigma`) and returns the uncertainty with which a fit of those
measurements would determine each thickness error and, with
`fit_index`, each index error, together with their correlations. No
tool time is needed. Here one normal-incidence transmittance spectrum
cannot separate thickness from index errors (uncertainties up to about
2 in the index, correlations of 1.0000 to four decimals), and adding the
reflectance at normal incidence does not help either: for a
non-absorbing stack `R = 1 - T` carries the same information, so only
the noise averages down. Adding spectra at 45 and 60 degrees in both
polarizations determines every index error to about 0.002, close to
the error bars the fit of example 14 reported for the same plan
(0.0018 to 0.0025). A plan that no measurement of this kind can
resolve is refused, and the message names the invisible combination:
two touching layers of the same index show only their total thickness,
so making layer 2 thicker and layer 1 thinner by the same amount
(relative errors in the proportion 0.8 to -0.6, because the layers are
0.06 and 0.08 um thick) changes no spectrum.

The prediction is the inverse Fisher information,
`(J^T W J)^-1`, with `J` the exact Jacobian of the planned spectra and
`W` the inverse noise variances. For independent Gaussian noise this
is the smallest covariance any unbiased fit can reach (the Cramer-Rao
bound; C. R. Rao, Bull. Calcutta Math. Soc. 37, 81 (1945)), and it is
the uncertainty the recovery functions report after a fit. It is a
first-order prediction: it holds while the spectrum changes linearly
over the predicted uncertainty. In the tests, the scatter of 200
actual fits matches it within 7 % at 0.1 % noise, but is 17 % to 33 %
larger at 0.3 % noise for a stack whose errors are then determined only
to about 1 %. It does not include errors of the model (a wrong
substrate index, a missing back face) or of the instrument's
calibration, and a fit can still find a distant second solution. A
small predicted uncertainty is necessary for a reliable recovery, not
sufficient.

## 21. Planning the optical monitoring of a run

```python
import warnings
import numpy as np
import fabtwin as ft

t = np.array([0.075, 0.098, 0.066, 0.118])    # recipe (um); layer 3 is grown first
n = np.array([2.1, 1.46, 2.1, 1.46])           # indices at the monitor wavelength
for lam_mon in (0.52, 0.60):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p = ft.monitoring_plan(lam_mon, t, n, n_sub=1.52, sigma_signal=0.001)
    print(f"monitor at {lam_mon} um, noise 0.1 % in T:")
    for j in p.order:
        print(f"  layer {j}: stop at T = {p.cutoff[j]:.4f}, "
              f"{p.turning_points[j]} turning point(s) before, "
              f"thickness error +/- {1e3 * p.sigma_t[j]:.2f} nm")
    for w in caught:
        print("  warning:", str(w.message).split(":")[0])
```

```
monitor at 0.52 um, noise 0.1 % in T:
  layer 3: stop at T = 0.9684, 1 turning point(s) before, thickness error +/- 4.54 nm
  layer 2: stop at T = 0.7427, 1 turning point(s) before, thickness error +/- 0.77 nm
  layer 1: stop at T = 0.9527, 1 turning point(s) before, thickness error +/- 0.45 nm
  layer 0: stop at T = 0.5346, 1 turning point(s) before, thickness error +/- 0.16 nm
monitor at 0.6 um, noise 0.1 % in T:
  layer 3: stop at T = 0.9712, 1 turning point(s) before, thickness error +/- nan nm
  layer 2: stop at T = 0.7354, 0 turning point(s) before, thickness error +/- nan nm
  layer 1: stop at T = 0.9602, 1 turning point(s) before, thickness error +/- 0.92 nm
  layer 0: stop at T = 0.4666, 2 turning point(s) before, thickness error +/- nan nm
  warning: layer(s) 0, 2, 3 end too close to a turning point of the monitor signal at 0.6 um (nonlinearity above 0.1)
```

Many deposition machines stop each layer with an optical monitor: a
beam at one wavelength shines through the growing coating, and the
layer is stopped when the transmittance (or reflectance) reaches a value computed from
the recipe ("level monitoring"; G. J. Kopec, Optica Applicata 17(1),
33 (1987)). While a layer grows, the signal rises and falls. At a
maximum or minimum (a turning point) it hardly changes with
thickness, so noise in the signal becomes a large thickness error.
`monitoring_plan` computes, for one monitor wavelength and before any
run, the value at which each layer is stopped (`cutoff`), the slope of
the signal there, how many turning points the layer passes, and the
thickness error that a stated signal noise causes,
`sigma_t = sigma_signal / |slope|`. Layer 3 is grown first, because
layer 0 is the one next to the incidence medium. The `n` given are the
indices at the monitor wavelength (with dispersion: `n0 * S(lam_mon)`).

The formula is first order, so it is only trusted while the signal is
close to a straight line over `+/- sigma_t`. When a layer ends too
close to a turning point (`nonlinearity` above 0.1), its `sigma_t` is
NaN with a warning, as at 0.60 um above. At 0.52 um every layer can be
stopped, but layer 3 only to about 4.5 nm, because it ends on a flat
part of its curve. The [monitoring tutorial](tutorials.md) scans many
monitor wavelengths for a designed filter and checks the predictions
against simulated stops.

## 22. The errors of a whole monitored run

```python
import numpy as np
import fabtwin as ft

t = np.array([0.075, 0.098, 0.066, 0.118])    # the recipe of example 21
n = np.array([2.1, 1.46, 2.1, 1.46])
e = ft.monitoring_errors(0.47, t, n, sigma_signal=0.001, n_sub=1.52)
print("layer  alone (nm)  whole run (nm)")
for j in e.order:
    print(f"{j:5d} {1e3 * e.sigma_t_independent[j]:11.3f} {1e3 * e.sigma_t[j]:15.3f}")
print("correlation of layers 0 and 1:", round(e.correlation[0, 1], 3))

# the same runs without the linearization: 4000 simulated runs
runs = ft.simulate_monitored_runs(0.47, t, n, sigma_signal=0.001,
                                  n_runs=4000, seed=1, n_sub=1.52)
print("simulated (nm):", np.round(1e3 * (runs - t).std(axis=0, ddof=1)[e.order], 3))

# a twin of the monitored machine, for scoring designs
twin = e.twin()
print("twin relative sigma:", np.round(np.sqrt(np.diag(twin.cov))[:4], 4))
```

```
layer  alone (nm)  whole run (nm)
    3       3.541           3.541
    2       0.320           0.724
    1       0.249           0.603
    0       0.080           0.234
correlation of layers 0 and 1: -0.498
simulated (nm): [3.605 0.729 0.61  0.235]
twin relative sigma: [0.0031 0.0062 0.011  0.03  ]
```

`monitoring_plan` gives each layer's thickness error as if the layers
below it were exact ("alone"). In a real run they are not. Layer 2 is
stopped when the signal of the stack as deposited reaches its
cut-off, so the 3.5 nm error of layer 3 moves the stop of layer 2, and
so on up the stack. `monitoring_errors` (new in 0.11.0) carries the
errors through the whole run, to first order: with `A[j, k]` the
change of the signal at the stop of layer `j` per um of layer `k`,
the errors are `dt = -A^-1 (e + offset)`, where `e` is the noise at
each stop. Here the top layer's error is almost three times its error
alone, and the errors of neighboring layers are correlated. With
independent noise at every stop, a layer's whole-run error is never
smaller than its error alone. `simulate_monitored_runs` simulates the
same runs layer by layer without the linearization (root finding on
the forward optics). Its scatter agrees with the prediction here
within 2 %, and the tests hold the two together. `signal_offset=`
adds a constant error of the monitor (a calibration offset), or,
since 0.12.0, one value per stop (an array indexed like the recipe)
for a monitor whose calibration drifts during the run; the thickness
errors it causes are then `G o`, with `o` the offsets at the stops.
`.twin()` gives a `GaussianTwin` of the monitored machine for
`evaluate_under_process` or `robustify`. As for `monitoring_plan`, a
run in which a layer ends too close to a turning point for the errors
it receives is refused: at 0.52 um, the wavelength of example 21,
layer 2 is.

## 23. A plate of a glass that absorbs a little

```python
import warnings
import numpy as np
import fabtwin as ft

lam = np.linspace(0.40, 0.80, 121)
S = ft.dispersion_shape(lam, 0.550)
t0 = np.array([0.070, 0.095, 0.060, 0.110, 0.080])    # the recipe of example 17
n0 = np.array([2.2, 1.5, 2.2, 1.5, 2.2])
xt = np.array([0.03, -0.02, 0.015, 0.01, -0.025])     # what the tool did (unknown)

# A 1 mm plate of a glass that absorbs a little: the fused-silica index
# with k = 1e-6 added (an illustrative value, not a measured glass).
nsub = ft.SIO2_MALITSON1965.n(lam) + 1e-6j
plate = dict(n_exit=1.0, sub_thickness_um=1000.0)

bare = ft.transmittance(lam, [], np.zeros((0, lam.size)), 1.0, nsub, **plate)
n, k = nsub[60].real, nsub[60].imag
print(f"bare plate at {lam[60]:.2f} um: T = {bare[60]:.4f}, without the "
      f"absorption {2 * n / (n ** 2 + 1):.4f}; one pass through 1 mm keeps "
      f"{np.exp(-4 * np.pi * k * 1000.0 / lam[60]):.4f}")
T = ft.transmittance(lam, t0 * (1 + xt), n0[:, None] * S, 1.0, nsub, **plate)
T_meas = np.clip(T + np.random.default_rng(7).normal(0, 2e-3, lam.size), 0, 1)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    rec = ft.errors_from_spectrum(lam, T_meas, t0, n0, S, n_sub=nsub.real,
                                  sigma_T=2e-3, n_exit=1.0)
print("absorption ignored: ", np.round(rec.dt_over_t, 4), f"chi2 p = {rec.chi2_pvalue:.0e}")
print("  warning:", str(caught[0].message).split(":")[0])
rec = ft.errors_from_spectrum(lam, T_meas, t0, n0, S, n_sub=nsub,
                              sigma_T=2e-3, **plate)
print("absorption included:", np.round(rec.dt_over_t, 4), f"chi2 p = {rec.chi2_pvalue:.2f}")
print("  +/-               ", np.round(rec.sigma, 4))
print("true:               ", xt)
```

```
bare plate at 0.60 um: T = 0.9135, without the absorption 0.9329; one pass through 1 mm keeps 0.9793
absorption ignored:  [-0.061   0.0213  0.1084 -0.0712  0.0189] chi2 p = 1e-43
  warning: chi2 = 466.7 for 116 degrees of freedom (p = 1.39e-43)
absorption included: [ 0.0375 -0.0436  0.0423 -0.0021 -0.0193] chi2 p = 0.99
  +/-                [0.0092 0.0242 0.0264 0.0107 0.0037]
true:                [ 0.03  -0.02   0.015  0.01  -0.025]
```

Example 17 assumed a plate that absorbs nothing. Some glasses absorb a
little, and then the loss depends on how thick the plate is, which is
why up to 0.11.0 an absorbing substrate was refused with `n_exit`.
`sub_thickness_um` (new in 0.12.0) gives that thickness, in um. Each
pass through the plate then keeps the fraction
`exp(-4 pi d Im(n cos theta) / lam)` of the light, about 98 % here,
and the bounces between the coating and the back face are summed with
that loss. Fitting the spectrum as if the glass did not absorb asks
the layers to explain a 2 % loss: the answer is wrong (layer 3 comes
out at +0.108 instead of +0.015), and the chi-square check flags it.
With the absorption included, the fit is consistent with the noise and
every error lies within 1.6 of its error bars of the truth. The value
of `k` has to come from your own glass (for example from the
transmittance of an uncoated plate of known thickness); the package
has no built-in data for absorbing glasses. The tests compare such
plates with the independent `tmm` package and with the closed form of
a bare absorbing plate. `sub_thickness_um` works the same way in
`stack_rt`, `reflectance`, `stack_rta_and_grads` (with exact
derivatives), `errors_from_spectra`, `recovery_precision` and
`OpticalModel`, and since 0.13.0 in the monitoring functions
(example 25). `A = 1 - R - T` then includes the light the plate
absorbs.

## 24. A monitored run whose layer indices are off

```python
import numpy as np
import fabtwin as ft

t = np.array([0.075, 0.098, 0.066, 0.118])    # the recipe of example 21
n = np.array([2.1, 1.46, 2.1, 1.46])           # indices at the monitor wavelength
# The deposited indices scatter by 0.003 from run to run, correlated
# between neighboring layers (illustrative values).
i = np.arange(4)
cov_n = 0.003 ** 2 * 0.5 ** np.abs(i[:, None] - i[None, :])
alone = ft.monitoring_errors(0.47, t, n, sigma_signal=0.001, n_sub=1.52)
e = ft.monitoring_errors(0.47, t, n, sigma_signal=0.001, n_sub=1.52,
                         index_cov=cov_n)
print("layer  signal noise only  with index errors  +0.01 in its index (nm)")
for j in e.order:
    print(f"{j:5d} {1e3 * alone.sigma_t[j]:18.3f} {1e3 * e.sigma_t[j]:18.3f} "
          f"{10 * e.index_propagation[j, j]:24.2f}")
r = e.cross_covariance[3, 3] / (e.sigma_t[3] * np.sqrt(cov_n[3, 3]))
print(f"correlation of the thickness and index errors of layer 3: {r:.3f}")

# the same runs without the linearization: 4000 simulated runs
rng = np.random.default_rng(1)
dn = rng.normal(size=(4000, 4)) @ np.linalg.cholesky(cov_n).T
runs = ft.simulate_monitored_runs(0.47, t, n, sigma_signal=0.001,
                                  n_runs=4000, seed=2, n_sub=1.52,
                                  index_errors=dn)
print("simulated (nm):", np.round(1e3 * (runs - t).std(axis=0, ddof=1)[e.order], 3))
print("simulated correlation, layer 3:",
      round(np.corrcoef(runs[:, 3] - t[3], dn[:, 3])[0, 1], 3))
twin = e.twin()                       # thickness and index errors together
print("twin index sigma:", np.round(np.sqrt(np.diag(twin.cov))[4:], 4))
```

```
layer  signal noise only  with index errors  +0.01 in its index (nm)
    3              3.541              3.860                    -5.12
    2              0.724              0.770                     0.78
    1              0.603              0.680                    -0.43
    0              0.234              0.295                    -0.09
correlation of the thickness and index errors of layer 3: -0.398
simulated (nm): [3.901 0.778 0.687 0.292]
simulated correlation, layer 3: -0.385
twin index sigma: [0.003 0.003 0.003 0.003]
```

A level monitor stops each layer when the signal reaches the cut-off
computed from the recipe. If a layer comes out with another index, its
signal reaches the cut-off at another thickness, and the layers after
it start from a different stack. `monitoring_errors` (new in 0.13.0:
`index_mean=`, `index_cov=`) adds these index errors to the signal
noise, to first order: with `B[j, k]` the change of the signal at the
stop of layer `j` per unit index of layer `k`, the thickness errors
are `dt = G (e + o) + G B dn`. Layer 3 changes most, by -5.1 nm for an
index 0.01 higher, because it ends on a flat part of its monitoring
curve (example 21), where a small change of the signal moves the stop
a long way. Its thickness and index errors are then correlated, and
`.twin()` keeps that correlation, so a design scored or robustified
with this twin sees both errors together. `simulate_monitored_runs`
takes the index errors of every run (`index_errors=`) and simulates the
same runs without the linearization; here its scatter agrees with the
prediction within 1.1 %. A layer index that drifts down the stack is
one mean value per layer (`index_mean`). The index errors are those at
the monitor wavelength; for a dispersive design,
`.twin(index_shape=S(lam_mon))` converts them to the reference
wavelength of the design.

## 25. Monitoring through a plate that absorbs

```python
import numpy as np
import fabtwin as ft

t = np.array([0.075, 0.098, 0.066, 0.118])    # the recipe of example 21
n = np.array([2.1, 1.46, 2.1, 1.46])
# The monitor measures through the whole 1 mm plate, back face included.
# A clear glass, and one with k = 2e-5 (illustrative, not a measured glass).
for k in (0.0, 2e-5):
    p = ft.monitoring_plan(0.47, t, n, n_sub=1.52 + 1j * k, n_exit=1.0,
                           sub_thickness_um=1000.0, sigma_signal=0.001)
    print(f"k = {k:g}: cut-offs {np.round(p.cutoff[p.order], 4)}, "
          f"thickness errors (nm) {np.round(1e3 * p.sigma_t[p.order], 3)}")
```

```
k = 0: cut-offs [0.9257 0.7388 0.8796 0.6895], thickness errors (nm) [3.852 0.342 0.27  0.085]
k = 2e-05: cut-offs [0.5417 0.4299 0.5141 0.4007], thickness errors (nm) [6.401 0.575 0.45  0.143]
```

Up to 0.12.0 the monitoring functions refused a substrate that
absorbs. With `sub_thickness_um` (new in 0.13.0 in `monitoring_plan`,
`monitoring_errors` and `simulate_monitored_runs`) the monitor signal
includes the loss in the plate: here one pass through 1 mm keeps
`exp(-4 pi k d / lam)`, 59 % of the light, the signal and its slopes
are smaller, and the same 0.1 % noise in `T` gives thickness errors
about 1.7 times larger. The tests compare the cut-offs with the independent
`tmm` package and the simulated stops with root finding on `stack_rt`.

## 26. How many layers? Needle optimization

```python
import numpy as np
from fabtwin import DesignBox, inverse_design, needle_design

# Broadband antireflection coating on glass (n = 1.52) for 420-680 nm,
# from two deposition materials (illustrative, without dispersion):
# a high index of 2.35 (material 0) and a low index of 1.46 (material 1).
lam = np.linspace(0.42, 0.68, 53)                 # um
w = np.full(lam.size, 1.0 / lam.size)             # merit: mean transmittance
mats = [2.35, 1.46]

one = needle_design(lam, mats, [1], [0.1], w=w, const=0.0, n_sub=1.52)
r = needle_design(lam, mats, [1], [0.4], w=w, const=0.0, n_sub=1.52, dz=0.005)
print(f"best single layer: {1e3 * one.t[0]:.1f} nm, mean reflectance "
      f"{100 * (1 - one.merit):.2f} %")
print(f"needle design: {r.layers.size} layers, materials {r.layers.tolist()}, "
      f"mean reflectance {100 * (1 - r.merit):.3f} %, needle optimal: {r.needle_optimal}")
print("thicknesses (nm):", np.round(1e3 * r.t, 1).tolist())

# the fixed-layer engine with the same 7-layer order, for comparison
box = DesignBox.thickness_only(7, 0.002, 0.25, np.where(r.layers == 0, 2.35, 1.46))
_, _, J, _ = inverse_design(lam, np.ones(lam.size), w, 0.0, box, n_sub=1.52, seed=0)
print(f"inverse_design, same 7 layers: mean reflectance {100 * (1 - J):.3f} %")
```

```
best single layer: 90.6 nm, mean reflectance 2.88 %
needle design: 7 layers, materials [1, 0, 1, 0, 1, 0, 1], mean reflectance 0.109 %, needle optimal: True
thicknesses (nm): [90.9, 64.7, 7.7, 40.0, 50.4, 7.8, 104.9]
inverse_design, same 7 layers: mean reflectance 0.885 %
```

`inverse_design` moves the thicknesses of a stack whose number of
layers and materials you fix. `needle_design` (new in 0.14.0) also
chooses them, by the needle method of commercial thin-film programs.
It refines the thicknesses, then computes for every depth of the stack
and every other material how fast the merit would rise if a very thin
layer (a needle) of that material were inserted there, inserts the
best needle, refines again and removes layers that shrink away. It
stops when no needle helps. From one thick low-index layer it builds a
7-layer coating that reflects 0.109 % on average, against 2.88 % for
the best single layer. The fixed-layer engine, given the same seven
layers in the same order, ends at 0.885 % with its default budget: the
needle method arrives at a good arrangement by growing it, where
random probes in seven dimensions rarely land near one. Starting from
the best single layer itself (`[0.1]`) gives no needle, because no thin
layer helps that design; a thicker start, as here, leaves room. The
design is for perfect fabrication: give the result to `robustify`
before it is made.
