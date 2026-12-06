# Limits, and when it refuses

## When it refuses, and why

`fabtwin` raises an error instead of guessing when:

- a wavelength is outside a Sellmeier formula's valid range or a
  table's measured range;
- a measured table has no `reference`, is not strictly increasing, has
  non-positive `n` or negative `k`, or is asked for `.n()` while it
  has non-zero `k`;
- an index has a negative imaginary part (gain, not absorption);
- the gradient functions (and so `inverse_design`, `robustify`,
  `errors_from_spectrum`) get a complex thickness, index, dispersion
  shape, substrate index or incidence index: they cover
  non-absorbing stacks only (the shape, substrate and incidence cases
  are new in 0.6.1);
- array shapes do not match (layer indices vs thicknesses and
  wavelengths, a per-layer shape that is not `(N, L)`, error vectors
  not of length `2N`);
- a notch or bandpass layout leaves no wavelengths in a band;
- a design box is inverted, has a non-positive thickness bound, or is
  fully frozen (nothing to design);
- a `FabTwinConfig` gets frozen or per-layer bounds (its recipe
  normalization divides by `hi - lo`);
- process parameters are out of range (`rho` outside [0, 1), negative
  noise, `p_flake` not a probability);
- a trace file has the wrong header, no rows, a wrong number of
  fields, a duplicate or missing layer, or runs with different layer
  counts; or trace arrays have different shapes, non-finite values or
  non-positive thicknesses;
- `errors_from_spectrum` has fewer wavelengths than layers, a measured
  `T` outside [0, 1], no converged fit, a combination of layers the
  spectrum cannot see, or two different answers that fit equally well;
- `runs_for_twin_mean` gets fewer than 8 pilot runs, a pilot with zero
  variance in every component, or a target that is not positive;
  `design_recipes` gets fewer candidates than recipes;
- a conformal level cannot be certified with the number of held-out
  scores (the message names the minimum), or scores are negative;
- `cvar` gets no values or `alpha` outside (0, 1]; `pass_fail` gets an
  empty stop or pass mask; `GaussianTwin` gets fewer than 2 error
  vectors; `twin_fidelity_report` gets no designs;
- `errors_from_spectrum` gets a `sigma_T` that is not positive and
  finite; `weights_from_reflectance` gets weights that are not 1-D;
  `pol` is not `"s"` or `"p"`;
- the `twin_jax` functions are called without JAX installed
  (`ImportError` naming the extra);
- new in 0.7.0: `stack_rta_and_grads` gets an absorbing incidence
  medium, an angle outside [0, 90) degrees, a polarization other than
  `"s"`, `"p"`, `"u"`, or a layer exactly at its critical angle (no
  derivative there); an `OpticalModel` gets a bad condition; a merit
  gets an empty band, negative weights or a non-positive sharpness;
  a design or robust function gets neither weights nor `model=`;
  `robustify` gets an unknown estimator or `"ru"` with mean-variance;
  `TwinEnsemble` gets fewer than 4 runs or 1 member;
  `errors_from_spectra` gets no measurements, a quantity other than
  `T` or `R`, fewer values than unknowns, an ill-conditioned or
  non-unique fit; `drift_test` gets fewer than 2 runs per group or
  fewer than 19 permutations; `mondrian_quantiles` has a group too
  small for the level; `reoptimize_remaining` gets no deposited or no
  remaining layers; `GaussianTwin.conditional` gets repeated or
  invalid indices;
- new in 0.8.0: with `n_exit`, an absorbing incidence medium,
  substrate or exit medium, a non-positive index, or an angle at which
  no light travels in the substrate (beyond its critical angle: the
  back face then plays no role); `yield_interval` gets a non-boolean
  array, `k > n` or a confidence outside (0, 1); `cvar_interval` and
  `cvar_difference` get fewer than `min_tail` (20 by default) draws in
  the tail, and `cvar_difference` gets paired samples of different
  lengths;
- new in 0.9.0: `stack_rt`, `transmittance` and `reflectance` get an
  angle that is not finite or is larger than pi/2 in size (0.8.0
  silently used `pi - theta`; a negative angle still gives the same
  result as the positive one); `notch_weights` or `bandpass_weights`
  get a negative `half_um` or `guard_um` (the bands would overlap);
  `errors_from_spectrum` or `errors_from_spectra` get a search
  half-width (`max_error`, `max_index_error`) that is not positive
  (before, this surfaced as "no multi-start converged"), or
  `errors_from_spectra` gets `n_boot` with no noise level and no
  degrees of freedom to estimate one; `load_traces_csv` names the line
  of a field that is not a number; `load_spectrum_csv` and
  `recovery_precision` refuse what examples 19 and 20 describe;
- new in 0.10.0: `monitoring_plan` gets a monitor wavelength or a
  thickness that is not positive, indices that do not match the
  thicknesses or have a non-positive real part, a quantity other than
  `"T"` or `"R"`, a `sigma_signal` that is not positive, or fewer than
  8 points per quarter wave. It returns NaN for `sigma_t`, with a
  warning, for a layer that ends too close to a turning point of the
  monitor signal (the first-order error would not be trustworthy);
- new in 0.11.0: `monitoring_errors` refuses the same inputs as
  `monitoring_plan`, a missing or non-positive `sigma_signal`, a
  non-finite `signal_offset`, and a run in which some layer ends too
  close to a turning point for the errors it receives (the message
  names the layers); `simulate_monitored_runs` refuses a `noise` array
  that is not `(n_runs, N)` and finite, `noise` together with
  `sigma_signal` or `n_runs`, and a missing or non-whole `n_runs`. A
  simulated stop that the signal cannot reach on its branch of the
  monitoring curve is NaN, with a warning, not a number;
- new in 0.12.0: `stack_rt`, `transmittance` and `reflectance` get
  oblique incidence from an absorbing incidence medium (`n_inc sin
  theta` would be complex); `sub_thickness_um` is given without
  `n_exit`, or is not positive and finite, or the substrate has gain;
  `cvar` (and so `tail_statistics`, `evaluate_under_process`,
  `distribution_distances`) gets a NaN value, which cannot be ranked;
  `transmittance_jax` (and so `merit_jax`, `robustify_gan`) gets a
  complex input; `signal_offset` is neither a number nor one finite
  value per layer;
- new in 0.13.0: the optics (`stack_rt`, `transmittance`,
  `reflectance`, `stack_rta_and_grads`, `transmittance_and_grads`,
  `merit_and_grad`, and everything built on them) get a wavelength
  that is not positive and finite, or a thickness that is negative or
  not finite (a thickness of 0 is allowed); `cvar_objective_and_grad`,
  `ru_objective_and_grad` and `robustify` get an `alpha` outside
  (0, 1] (not checked with `mean_variance=True`, which does not use
  it) or no draws (`K` below 1); `DepositionProcess` gets
  `beta_t <= -1`; `monitoring_errors` gets index errors of the wrong
  shape or not finite, or an index covariance that is not symmetric
  and positive semi-definite; `simulate_monitored_runs` gets
  `index_errors` of the wrong shape, not finite, or making a layer
  index zero or negative; `MonitoringErrors.twin` gets an
  `index_shape` that is not positive.

## Limits

What 0.14.0 adds, and its limits:

- **Needle optimization.** `needle_design` finds the number of layers
  and their materials for a merit at a fixed set of materials, but
  like every local method it can end in a local optimum, and the
  result depends on the starting design: from a single layer that is
  already at its best (example 26: 90.6 nm) no needle helps, and a
  thicker start is needed. It stops when no needle raises the merit
  (`needle_optimal`) or when a needle that looked promising stops
  helping once the stack is refined and its thin layers are removed
  (`needle_optimal` is then False). It designs for perfect
  fabrication; make the result robust with `robustify` afterwards.
  The materials have fixed real indices (dispersion as one value per
  wavelength); absorption only as one `kext` for all layers, because
  per-layer `kext` cannot follow layers that come and go. Each scan
  costs one gradient per depth and material, so a fine `dz` on a thick
  stack is slow; the refinement is L-BFGS-B with layer thicknesses in
  `[0, t_max]`. Gradual evolution and other global steps of commercial
  programs are not included.

What 0.13.0 adds, and its limits:

- **Index errors in a monitored run.** `monitoring_errors` with
  `index_mean` and `index_cov` is first order in the index errors and
  in the signal noise, like the rest of it; over 20000 simulated runs
  of the tests' case (index errors of 0.002, 0.05 % signal noise) its
  standard deviations were within 1.8 % of the simulation. Each layer
  has one index through its whole thickness: an index that changes
  inside a layer (an inhomogeneous layer) is not modeled. The index
  errors are taken to be independent of the signal noise, and the
  turning-point check still uses only the curvature of each layer's
  own curve. The index errors themselves, their size and correlation,
  must come from you (for example from `errors_from_spectra` with
  `fit_index` on past runs); the package has no data for them. In this
  model a drifting deposition rate does not change a level-monitored
  stop, because the layer is stopped by its signal, not by time; a
  shutter that closes late (a time delay) is not modeled. `.twin()`
  converts the index errors to the reference wavelength by dividing
  them by `index_shape`, which assumes that an index error scales with
  the dispersion shape, as the package's layer model `n0 S(lam)` does.
- **Monitoring through an absorbing plate.** The same incoherent plate
  model as in 0.12.0; the incidence and exit media must be lossless.
- **Speed.** The scoring loops with `model=` now evaluate all designs
  at once. On the development machine (a 10-layer notch at 61
  wavelengths, two conditions in unpolarized light): 500 draws of
  `evaluate_under_process` 0.79 s -> 0.12 s, `inverse_design` with 300
  probes and one ascent step 0.45 s -> 0.07 s, 20 steps of `robustify`
  with `K = 64` 2.2 s -> 0.9 s (timings of one run each, on a shared
  machine). The merit function itself is still called once per
  design, and the gradients at oblique incidence cost more than the
  linear path's.
- **Spectrum fits.** The fitted thicknesses stay at least 0.001 of the
  recipe values; a fit that ends there is flagged by `at_bound`.

What 0.12.0 adds, and its limits:

- **Absorbing plates.** `sub_thickness_um` lets a thick substrate
  absorb. The model sums the bounces inside the plate in power, with a
  loss on each pass, so it is for a plate much thicker than the
  coherence length of the light, with flat, parallel faces and a bare
  back face, as before. The value of `k` must come from your glass;
  the package has no data for absorbing glasses. The incidence and
  exit media must still be lossless. The monitoring functions did not
  take `sub_thickness_um` (since 0.13.0 they do). In the tests the substrate's single-pass power runs from
  about 1e-4 to 1 (the `tmm` package used for the comparison holds it
  above 1e-30); a much more opaque plate gives `T` close to 0, as it
  should, but is not compared.
- **Absorbing incidence medium.** At normal incidence `T` is the
  transmitted power divided by the power of the incident wave. In an
  absorbing medium the incident and reflected waves interfere in the
  power flow, so `R + T` is not 1 there even for a lossless stack;
  `stack_rta_and_grads` (and so the design functions) still refuse an
  absorbing incidence medium.
- **A drifting monitor.** One signal offset per stop describes a
  monitor whose calibration drifts; you supply the offsets (for example
  from the drift rate and the time each layer is stopped). A drifting
  deposition rate or index was not modeled (since 0.13.0 an index
  error per layer is; see above).

What 0.11.0 adds, and its limits:

- **Whole monitored runs.** `monitoring_errors` is first order in the
  signal errors. It assumes cut-offs fixed from the recipe before the
  run (not recomputed during it), independent noise at every stop,
  and nothing else changing during the run (deposition rate, index,
  monitor drift; since 0.12.0 a drifting monitor can be given as one
  offset per stop, and since 0.13.0 an index error per layer). It refuses a run in which a layer ends too close to
  a turning point for the errors it receives; its check uses the
  curvature of that layer's own monitoring curve, not the second
  derivatives with respect to the layers below. In the tutorial its
  standard deviations are within 5 % of simulated runs.
  `simulate_monitored_runs` stops each layer on the branch of its
  curve that contains the recipe thickness; a controller that counts
  turning points differently, or stops at a turning point, is not
  modeled, and such stops come back as NaN. The twin of
  `MonitoringErrors.twin()` belongs to one recipe and has no index
  errors; combine it with an index model of your own if the indices
  vary (since 0.13.0: give that model to `monitoring_errors`, and the
  twin carries it).
- **Band edges.** A wavelength within `1e-9` of the largest wavelength
  of a band edge counts as on the edge; a grid finer than that is not
  meaningful.
- **Speed.** The linear-merit scoring loops now evaluate all designs
  in one call (`evaluate_under_process`, `induced_merits`,
  `random_search`, the probes of `inverse_design`); with `model=` they
  still evaluated one design at a time (since 0.13.0 they do not).

What 0.10.0 adds, and its limits:

- **Monitoring plans.** `monitoring_plan` plans level monitoring for
  the recipe as designed, one wavelength at a time. It does not follow
  how an error in one layer changes the monitor curves of the layers
  after it (real runs often recompute the cut-offs after each layer),
  and it does not model drift of the monitor or of the deposition
  rate. Its thickness error is first order in the signal noise; near a
  turning point it is refused rather than reported. The monitor beam
  comes from the growing side of the coating (the incidence medium,
  vacuum by default).
- **Opaque layers.** `stack_rt` and `stack_rta_and_grads` now stay
  finite for any absorption. `T` then underflows to 0 when it is below
  about `1e-308`. The lower-level `fabtwin.tmm.stack_BC` still returns
  the unscaled `B` and `C`, which can overflow.
- **Speed.** `robustify` (without `model=`) now evaluates all draws of
  a step at once, with the same numbers as before. With `model=` it
  still evaluated one draw at a time (since 0.13.0 it does not).

What 0.9.0 adds, and its limits:

- **Reading instrument files.** `load_spectrum_csv` reads plain-text
  tables; it does not read binary instrument formats or files with
  several scans in blocks one after another (it refuses the second
  block rather than mixing scans). It returns values as measured, and
  noise can put a measured `T` slightly below 0 or above 1, which the
  recovery functions refuse; how to treat such points is left to you.
- **Planning a measurement.** `recovery_precision` is a first-order
  prediction for independent Gaussian noise of the stated size, at the
  recipe (or at errors you give). It does not include model errors,
  instrument calibration errors or distant second solutions, and at
  larger noise the actual scatter can be larger (see example 20).

What 0.8.0 changed about the limits of 0.7.0:

- **Measured plates.** Up to 0.7.0 the substrate was always infinitely
  thick, so a spectrum of a real coated plate (back face included)
  could not be modeled, and fitting one gave wrong layer errors
  without any sign of trouble. `n_exit` now models the back face, and
  the recovery functions warn when the fit is inconsistent with the
  stated noise or stopped by the search box. What is left: the
  substrate, incidence and exit media must be non-absorbing (an
  absorbing substrate would need its thickness and internal loss,
  which are not modeled; lifted for the substrate in 0.12.0 with
  `sub_thickness_um`, see above); the back face must be bare (uncoated) and
  flat; the substrate is assumed much thicker than the coherence
  length of the light (the fringes of a thin, coherent substrate are
  not modeled); and the chi-square warning is only as good as the
  stated noise level.
- **How sure a number is.** `yield_interval`, `cvar_interval` and
  `cvar_difference` give the Monte-Carlo uncertainty of a yield or a
  CVaR. The yield interval is exact (conservative); the CVaR interval
  is a large-sample approximation that covers somewhat less than its
  level with few tail draws: in the tests' seeded simulation of a
  normal merit, a nominal 95 % interval covered the truth in 91.1 % of
  samples with 20 tail draws (the test asserts 88 % to 96 %) and
  93.2 % with 40 (asserted 91 % to 97 %). Neither says anything about
  whether the twin or process model is right.

What 0.7.0 changed about the limits of 0.6.1, and what is left:

- **Gradients.** The whole gradient path (design, robust design,
  spectrum recovery, correction) now works at any angle, for s, p and
  unpolarized light, with absorbing layers, through `model=`. The
  learned JAX twin's `robustify_gan` still uses its own
  normal-incidence, non-absorbing solver and linear merit; use a
  `GaussianTwin` or `TwinEnsemble` with `robustify(model=...)` for the
  other cases. An absorbing incidence medium is refused.
- **Merits.** Any differentiable function of `R`, `T` and `A` at one or
  several angles works (`OpticalModel`). `SpecMarginMerit` is a smooth
  stand-in for the pass/fail specification that never overstates it.
  The design is still found by local gradient ascent from random
  probes; nothing guarantees the global best.
- **CVaR estimate.** `estimator="ru"` has an unbiased gradient at any
  `K` (for the Rockafellar-Uryasev objective, whose maximum over the
  threshold is the CVaR); the default stays the paper's estimator. `TwinEnsemble` covers
  the uncertainty of a twin fitted to few runs. Neither can make a
  twin a fair model of a machine it has not observed.
- **Twin fidelity and drift.** `drift_test` detects a change in the
  machine, `novelty_pvalues` flags runs unlike the logged ones, and
  `reoptimize_remaining` corrects a run in progress. They cannot
  predict error patterns the machine has never shown, and a detected
  drift still means refitting the twin. The paper's yield gains were
  obtained with its simulated process, as were this package's
  examples.
- **Spectrum recovery.** Thickness and index errors can now be fitted
  together from several measurements (angles, polarizations, `R` and
  `T`); whether they are determined is decided case by case by the
  refusals, and one normal-incidence spectrum is still not enough.
  Error bars are still local (linear or bootstrap around the best
  fit); the dispersion shape of each layer is held at the recipe. (A
  plate's back face: see the 0.8.0 part above.)
- **Conformal guarantees.** `mondrian_quantiles` gives a guarantee per
  group, but only for groups with their own held-out runs; a guarantee
  for every recipe at once, without such runs, is impossible for any
  method of this kind (Barber et al., Information and Inference 10,
  455 (2021)). `AdaptiveConformal` keeps a long-run miss rate under
  drift; it says nothing about a single run.
- **Calibration design.** `refine=True` improves the greedy design by
  local exchanges; it is still not a proven optimum.
- Not included, by choice: specification-conditioned correction
  policies (the paper's Stage 3, which the paper treats as
  exploratory; `reoptimize_remaining` is a simpler, well-defined
  rule); neural forward surrogates (the paper's protocol study found
  the exact differentiable solver better in this setting: faster,
  exact, with exact gradients); and the paper's benchmark data (300
  designs / 48,300 samples / 400 traces), which stays with the
  companion repository and its Zenodo archive: `DepositionProcess`
  generates equivalent data instead.
- The programming interface may change before version 1.0.
