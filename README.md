# fabtwin

[![tests](https://github.com/TaN-MM-Org/fabtwin/actions/workflows/ci.yml/badge.svg)](https://github.com/TaN-MM-Org/fabtwin/actions)
[![PyPI](https://img.shields.io/pypi/v/fabtwin?cacheSeconds=3600)](https://pypi.org/project/fabtwin/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.22697049-blue)](https://doi.org/10.5281/zenodo.22697049)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`fabtwin` is a Python package for designing **multilayer optical
filters that still work after they are made**. A filter of this kind
is a stack of thin transparent layers (tens of nanometers each) on a
glass substrate; the thickness and refractive index of each layer
decide which colors of light pass and which are blocked. A
deposition machine never builds exactly the stack you asked for. The
package learns how *your* machine tends to err from its past runs,
and then changes the design so that the worst few percent of the
devices it makes are as good as possible, because those decide how
many devices pass the specification.

It answers questions such as:

- What does this layer stack transmit and reflect, at each wavelength?
- Which layer thicknesses and indices give the best filter, if
  fabrication were perfect, and how many layers of which materials
  should it have?
- Given logs of past runs (the recipe sent to the machine and what came
  out), what does a statistical model of the machine's errors look
  like, and how well does it match runs it has not seen?
- Which design keeps its worst 5 or 10 % of fabricated devices best?
- From one measured transmission spectrum of a finished stack, how far
  was each layer from its target thickness, and can that even be told
  apart?
- Which recipes should the calibration runs use, and how many runs are
  needed?
- What error band around a prediction holds for a stated fraction of
  new runs, without trusting any model, and how does it keep holding
  while the machine drifts?
- Has the machine changed since the twin was fitted, and is a new run
  unlike anything it has done before?
- From measurements at several angles, how far were both the
  thicknesses and the indices from the recipe?
- Halfway through a run, how should the remaining layers change to
  make up for the errors already made?
- A spectrophotometer measured a coated glass plate, back face and
  all, perhaps of a glass that absorbs a little: what does the coating
  alone say about the layer errors?
- How sure is a yield or a worst-10 % merit computed from a few
  hundred simulated devices, and is one design really better than
  another?
- How do I read the spectrum file my spectrophotometer wrote?
- Before booking the instrument: which measurements (angles,
  polarizations, `R` or `T`) would pin down each layer's error, and to
  what precision?
- The machine stops each layer with an optical monitor: at which
  monitor wavelength does every layer stop reliably, and how large is
  the thickness error that the monitor's noise causes?
- Over a whole monitored run, where each layer is stopped on the stack
  as actually deposited, so that the errors of one layer move the
  stops of the next: how large and how correlated are the thickness
  errors, and what do they do to the worst devices?
- If the deposited layers do not have the recipe index, how does the
  monitor turn that into thickness errors?

The optics are computed with the standard exact transfer-matrix
method, and the design gradients with a derivative derived by hand
(the "adjoint"), so the core runs on NumPy and SciPy alone. It is the
generalized library form of the FabGAN-ID framework (Mahim, Islam,
Rahman and Mohsin, *IEEE Sensors Journal*, 2026,
[doi:10.1109/JSEN.2026.3732239](https://doi.org/10.1109/JSEN.2026.3732239)).
An optional extra
adds the paper's learned generative error model (a conditional
WGAN-GP) in JAX. The guiding rule, from the paper:

> Learn what cannot be simulated; differentiate what can.

The main results are checked by automated tests against closed-form
answers, an independent optics code, or a second independent
calculation (see [How the results are checked](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/checks.md)).
When an input is outside what a function can answer reliably, it
raises an error that says why, instead of returning a number that
looks fine but is not.

## Install

```
pip install fabtwin              # core: optics, adjoint, Gaussian twins, CVaR design
pip install 'fabtwin[twin]'      # adds JAX and optax for the learned WGAN-GP twin
```

The core needs Python 3.10 or newer, NumPy 1.26 or newer and SciPy
1.11 or newer. The `[twin]` extra adds JAX 0.4.30 or newer and optax
0.2 or newer; nothing outside `fabtwin.twin_jax` imports JAX.

Units and conventions are listed in [the guide](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/guide.md).

## A first look

**1. Transmittance of a stack, checked against textbook answers**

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

More in [the examples](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/examples.md).

## Where to read on

- [Examples](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/examples.md): 25 short examples, each with the output it prints.
- [Tutorials](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/tutorials.md): complete analyses, from data to a result with error bars.
- [Words, units and conventions](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/guide.md): the terms used here, explained in plain words, and every unit and sign convention.
- [What is in the package](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/reference.md): every function, grouped by task.
- [How the results are checked](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/checks.md): what each test compares with and how closely, and the mistakes fixed in earlier versions.
- [Limits](https://github.com/TaN-MM-Org/fabtwin/blob/main/docs/limits.md): when the package refuses an input and why, and what it deliberately does not do.
- [CHANGELOG](https://github.com/TaN-MM-Org/fabtwin/blob/main/CHANGELOG.md): what changed in each version.

## Where it comes from

The package is the reusable library form of the FabGAN-ID framework
of the associated paper. The paper's companion repository reproduces
the paper itself (a fixed 20-layer SiNx notch platform, with JAX
throughout); `fabtwin` generalizes it to any layer count, design box,
wavelength grid, cited material and linear merit, and replaces JAX
autodiff in the core with the hand-derived adjoint so the core needs
only NumPy and SciPy. The paper is a simulation study and names a twin
trained on real in-situ monitoring data as the essential next step;
the trace-file interface is meant for that.

T. M. Mahim, M. N. Islam, M. M. Rahman, A. S. M. Mohsin, "FabGAN-ID:
Learning the Fabrication Process for Yield-Aware Inverse Design of
Multilayer Photonic Sensor Filters", *IEEE Sensors Journal*, early
access, published online 8 October 2026,
[doi:10.1109/JSEN.2026.3732239](https://doi.org/10.1109/JSEN.2026.3732239).
Volume and page numbers are not yet assigned. Companion repository:
[Learned-generative-process-twins...](https://github.com/Tanvir-Mahmud-Mahim/Learned-generative-process-twins-for-yield-aware-inverse-design-of-multilayer-photonic-sensor)
(benchmark archived on Zenodo, doi:10.5281/zenodo.21315793).

## Citing, support and license

If `fabtwin` helps your work, please cite it together with the
associated paper above. In BibTeX:

```bibtex
@article{mahim2026fabganid,
  author  = {Mahim, Tanvir M. and Islam, Md Nahin and Rahman, M. Mosaddequr and Mohsin, Abu S. M.},
  title   = {{FabGAN-ID}: Learning the Fabrication Process for Yield-Aware Inverse Design of Multilayer Photonic Sensor Filters},
  journal = {IEEE Sensors Journal},
  year    = {2026},
  note    = {Early access},
  doi     = {10.1109/JSEN.2026.3732239}
}
```

Every release is archived on Zenodo under the
concept DOI
[10.5281/zenodo.22697049](https://doi.org/10.5281/zenodo.22697049),
which always resolves to the latest version.
[CITATION.cff](CITATION.cff) has the details.

The package is written and maintained by Tanvir Mahmud Mahim
(Department of Electrical and Electronic Engineering, BRAC University),
who reviews every change and takes the final decision on scope and
releases. There is no separate governance body; design questions are
discussed in the open in issues and pull requests, and the standing
rule of [CONTRIBUTING.md](CONTRIBUTING.md) binds the maintainer exactly
as it binds contributors: a change that touches physics arrives with a
test, and a constant arrives with its source. Questions and bug
reports are welcome in the
[issue tracker](https://github.com/TaN-MM-Org/fabtwin/issues).

Licensed under Apache-2.0.
