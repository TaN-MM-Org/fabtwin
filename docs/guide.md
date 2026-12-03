# Words, units and conventions

## A short guide to the words used here

- **Stack, layer, substrate**: the filter is `N` layers on a
  substrate. Layer `i` has a thickness `t_i` (micrometers) and a
  refractive index `n_i`. Light arrives from the incidence medium
  (air, index 1, by default).
- **Transmittance `T`, reflectance `R`, absorptance `A`**: the
  fraction of light power that passes through, bounces back, or is
  absorbed, at each wavelength; `R + T + A = 1`. For layers that
  absorb nothing, `A = 0`. An absorbing material has a complex index
  `n + i k`; the **extinction coefficient** `k` sets how strongly it
  absorbs.
- **Layer order**: layer 0 is the one next to the incidence medium,
  layer `N - 1` the one on the substrate. A coating is grown on the
  substrate, so in a real run layer `N - 1` is usually deposited first
  (the simulated `DepositionProcess` instead runs its correlated noise
  and intermixing in array order, from layer 0).
- **Normal and oblique incidence; s and p polarization**: light
  arriving straight on (normal) or at an angle (oblique). At an angle,
  the result depends on the direction in which the light's electric
  field oscillates: across the plane of incidence (`"s"`) or within it
  (`"p"`); `"u"` is unpolarized light, the average of the two. Beyond
  the **critical angle** (light going from a higher to a lower index
  at a steep angle) no light travels into the lower-index medium; the
  wave there only decays (it is **evanescent**).
- **Thick substrate, back face**: by default the substrate is
  treated as infinitely thick: `T` is the light that enters it. A real
  plate (say 1 mm of glass) has a second, uncoated face, and a
  spectrophotometer measures what leaves that face, after light has
  bounced between the coating and the back face. The plate is far
  thicker than the distance over which the measuring light stays in
  step with itself (its coherence length), so these bounces add up as
  powers rather than as waves (**incoherently**). `n_exit` switches
  this on (new in 0.8.0). A plate that absorbs a little loses part of
  the light on every pass; `sub_thickness_um` gives its thickness so
  that this loss can be included (new in 0.12.0).
- **Transfer-matrix method (TMM)**: the standard exact calculation
  of `R` and `T` for a layer stack: one 2x2 matrix per layer,
  multiplied together (Macleod, *Thin-Film Optical Filters*).
- **Dispersion**: the index changes with wavelength. A **Sellmeier
  formula** is a fitted equation for `n(wavelength)`, valid only over
  the range it was fitted on. The package describes a layer's index
  as `n_i(lam) = n0_i * S(lam)`, where `n0_i` is the index at a
  reference wavelength and `S` is the **dispersion shape** of the
  material (exactly 1 at the reference wavelength).
- **Merit `J`**: one number scoring a spectrum, higher is better.
  The original design functions use a weighted sum `J = w . T + const`;
  since 0.7.0 a merit can be any smooth function of `R`, `T` and the
  absorbed fraction `A` (see `OpticalModel`). The built-in **notch**
  merit (block one laser line, pass everything else) is
  `J = 0.5 * (mean T in the pass bands) + 0.5 * (mean of 1 - T in the stop band)`:
  1 for a perfect notch, 0 for the exact opposite.
- **Gradient and adjoint**: the gradient says how `J` changes when
  each thickness or index changes a little. The **adjoint** is a way
  to get all of these at once, from two passes through the stack (one
  from the front, one from the back), however many layers there are.
  Here it is written out by hand, not produced by an
  automatic-differentiation library (software that derives gradients
  from code automatically).
- **Closed form, finite difference, standard error**: a closed-form
  answer is one given by an exact textbook formula. A (central) finite
  difference estimates a derivative by changing one input slightly up
  and down and comparing the two results. The standard error of an
  average is the typical size of its random error.
- **Design box**: the allowed range of each thickness and index. A
  range with equal lower and upper limits **freezes** that parameter
  (for example, the index of a fixed deposited material).
- **Recipe, run, trace**: a recipe is the stack you ask the machine
  for; a run is one deposition; a trace is the pair (recipe, what was
  actually made) for one run.
- **Error vector `x`**: one run's errors, that is, the relative thickness
  errors `t_made / t_recipe - 1` of every layer, followed by the index
  errors `n_made - n_recipe`. Length `2N`.
- **Process twin**: a statistical model that produces realistic
  error vectors, fitted to traces. `GaussianTwin` is a multivariate
  normal model; the optional learned twin is a **conditional
  WGAN-GP** (Wasserstein generative adversarial network with gradient
  penalty), a neural network trained to produce error vectors that
  look like the real ones, and whose errors may depend on the recipe.
- **Reference process**: `PAPER_PROCESS`, a simulated deposition
  machine with six kinds of error, used here to make example traces.
  It stands in for a real machine; it is not one.
- **CVaR (conditional value at risk)**: for a set of `K` merit
  values from simulated fabricated devices, `CVaR_alpha` is the mean
  of the `ceil(alpha * K)` smallest. With `alpha = 0.1` it is "the
  average of the worst 10 %". **Robustifying** a design means changing
  it to raise this number.
- **Yield**: the fraction of devices that meet a pass/fail
  specification.
- **Conformal prediction**: a way to turn held-out errors into an
  error band that contains a stated fraction of new runs, without
  assuming any model is right. It needs the new runs to be
  **exchangeable** with the held-out ones (roughly: from the same,
  unchanged process). A **Mondrian** version does this separately for
  each group of runs (for example each recipe). A **conformal p-value**
  ranks a new run among held-out ones: a small value means the run is
  unlike them.
- **Unbiased estimate, minibatch**: `robustify` estimates the
  gradient from a small random batch of simulated devices (a
  minibatch) at each step; an estimate is **unbiased** when its average
  over many batches equals the exact value.
- **Confidence interval**: a range computed from the data that
  contains the true value in a stated fraction (say 95 %) of repeated
  experiments. **Paired comparison**: two designs scored on the same
  random draws, so the noise they share cancels in their difference.
- **Permutation test, energy distance**: to ask whether two sets of
  runs come from the same machine, compute a distance between them
  (the energy distance, zero only for identical distributions), then
  see how often shuffling the runs between the two sets gives a
  distance at least as large; that fraction is the p-value.

## Install and requirements

```
pip install fabtwin              # core: optics, adjoint, Gaussian twins, CVaR design
pip install 'fabtwin[twin]'      # adds JAX and optax for the learned WGAN-GP twin
```

The core needs Python 3.10 or newer, NumPy 1.26 or newer and SciPy
1.11 or newer. The `[twin]` extra adds JAX 0.4.30 or newer and optax
0.2 or newer; nothing outside `fabtwin.twin_jax` imports JAX.

Units and conventions:

- Wavelengths and thicknesses are in **micrometers** (0.532 means
  532 nm).
- Indices of design layers are given at a reference wavelength and
  are real numbers. An absorbing material is written `n + i k` with
  `k >= 0`. The original gradient functions (`transmittance_and_grads`,
  `merit_and_grad`) are for non-absorbing stacks at normal incidence;
  the general ones added in 0.7.0 (`stack_rta_and_grads`, and every
  function that takes `model=`) also handle absorption and any angle.
- Angles are in radians; polarization is `"s"`, `"p"` or `"u"`
  (unpolarized).
- Error vectors are `(relative thickness errors, absolute index
  errors)`, as defined above.
- Merits are higher-is-better, and CVaR is taken over the **lower**
  tail (the worst devices).
