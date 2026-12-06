# What is in the package

Every name below is exported from `fabtwin` unless marked
`fabtwin.twin_jax`. Each docstring (`help(fabtwin.robustify)`, for
example) gives the inputs, units and conventions.

**Materials** (`fabtwin.materials`)

- `SellmeierMaterial(name, terms, lam_min, lam_max, reference)`: a
  Sellmeier formula with its valid range and a source; `sellmeier` is
  the bare formula without a range check.
- `SI3N4_LUKE2015`: silicon nitride, K. Luke et al., Opt. Lett. 40,
  4823 (2015), valid 0.310-5.504 um; `SIO2_MALITSON1965`: fused
  silica, I. H. Malitson, J. Opt. Soc. Am. 55, 1205 (1965), valid
  0.21-6.7 um. Both via the refractiveindex.info database (CC0).
- `TabulatedMaterial`: your measured table (example 9).
- `dispersion_shape(lam, lam0, material)`: `S(lam) = n(lam)/n(lam0)`;
  `layer_index(n_at_lam0, lam, lam0, material)`: `n0 * S(lam)`. This
  "one material, variable index" layer model follows the SiNx platform
  of Yesilyurt et al., Nanophotonics 12, 993 (2023).

**Optics** (`fabtwin.tmm`)

- `stack_rt`, `transmittance`, `reflectance`: exact transfer-matrix
  `R` and `T` for any stack, normal or oblique incidence, s or p
  polarization, absorbing layers allowed. New in 0.8.0: `n_exit=`
  (the index behind a thick, non-absorbing substrate) gives `R` and `T`
  of the whole plate, back face included (example 17). New in 0.12.0:
  with `n_exit`, `sub_thickness_um=` (the plate's thickness in um)
  lets the substrate absorb (example 23). An absorbing incidence medium
  is allowed at normal incidence only; `T` is then the transmitted
  power divided by the power of the incident wave.
- `notch_weights`, `bandpass_weights`: the two filter merits of the
  paper as weights `(w, const)`; `merit(T, w, const)` evaluates
  `w . T + const`. Since 0.11.0 a wavelength exactly on a band edge
  belongs to the band, also when round-off puts the computed edge just
  past it.
- `weights_from_reflectance(w_R, const)`: turns a merit written in
  terms of `R` (for a mirror) into one in terms of `T`, using
  `R = 1 - T`, which holds only for non-absorbing stacks.

**Gradients** (`fabtwin.adjoint`)

- `transmittance_and_grads(lam, t, n0, shape, ...)`: `T` and its
  derivatives with respect to every thickness and index.
  `merit_and_grad`: `J` and its derivatives. `shape` is one shared
  dispersion shape `(L,)` or one per layer `(N, L)` (for stacks of
  two or more materials). Normal incidence and non-absorbing layers
  only.

**Gradients at any angle, with absorption, and other merits**
(`fabtwin.gradients`, `fabtwin.merits`; new in 0.7.0)

- `stack_rta_and_grads(lam, t, n_layers, n_inc, n_sub, theta0_rad,
  pol)`: `R`, `T`, `A` and their derivatives with respect to every
  thickness, index real part and extinction `k`; `pol` is `"s"`, `"p"`
  or `"u"` (unpolarized); `n_exit=` as in `stack_rt` (new in 0.8.0),
  and `sub_thickness_um=` (new in 0.12.0).
  `layer_indices(n0, shape, kext)` builds `n0 * S + i k`.
- Merits: `LinearMerit(weights, const, quantity)` (`w . X + const` for
  `X` = `R`, `T` or `A`), `TargetMerit` (closeness to a target
  spectrum), `SpecMarginMerit` (a smooth pass/fail margin; `J > 0`
  guarantees the specification), `FunctionMerit` (your own).
- `OpticalModel(merit, conditions, kext, n_exit, sub_thickness_um)`:
  the merit, the measuring conditions (a list of
  `(angle, polarization)`), the fixed absorption of the layers, (new in
  0.8.0) the medium behind a thick substrate and (new in 0.12.0) the
  thickness of an absorbing substrate. `inverse_design`, `adam_ascent`,
  `random_search`, `robustify`, `cvar_objective_and_grad`,
  `evaluate_under_process`, `induced_merits`, `twin_fidelity_report`
  and `reoptimize_remaining` take it as `model=` (with `w, const`
  passed as `None`). `model_spectra` and `model_merit_and_grad` give
  the spectra and the merit with its gradient. Since 0.13.0 the
  scoring loops with `model=` (`evaluate_under_process`,
  `induced_merits`, `random_search`, the probes of `inverse_design`
  and the draws of `robustify`) put all designs into one solver call
  per condition, with the same numbers as before.

**Fabrication process and twins** (`fabtwin.process`, `fabtwin.twins`)

- `DepositionProcess`: a simulated deposition machine with six error
  mechanisms: a systematic thickness bias, an index drift through the
  stack, intermixing with the previous layer, correlated thickness
  noise that grows with layer thickness, skewed index noise, and rare
  particle defects that thicken one layer. Each size is a field you
  can change or set to zero. `PAPER_PROCESS` has the paper's values
  (field `reference`: Mahim et al., IEEE Sensors J. (2026), Sec. V-D;
  magnitudes per Yesilyurt 2023 / Wilbrandt 2008). Methods:
  `corrupt` (one run), `ensemble` (many runs of one recipe),
  `trace_dataset` (traces for many recipes), `deterministic_map` (the
  result with all randomness off).
- `errors_from_traces(rt, rn, ft, fn)` -> error vectors;
  `apply_errors(t, n, x)` does the reverse.
- `GaussianTwin(x, diagonal=False)`: a normal distribution fitted to
  error vectors (sample covariance, divisor `M - 1`; `diagonal=True`
  drops the correlations and, since 0.12.0, keeps the same variances);
  `sample_errors`, `sample`, and `transform(z)`
  (`mu + L z`: turns standard normal random numbers `z` into error
  vectors, where `mu` is the mean and `L L^T` the covariance; this
  lets `robustify` hold the random numbers fixed while it takes
  derivatives); `conditional(observed, values)` (new in 0.7.0): the
  twin given some error components already measured, from the exact
  Gaussian conditional distribution. Since 0.13.0 a measured
  component of zero variance in the twin (the index errors of a
  monitoring twin, for example) is accepted and changes nothing else.

**Risk and yield** (`fabtwin.risk`)

- `cvar(values, alpha)`: mean of the `ceil(alpha K)` smallest values
  (Rockafellar and Uryasev, J. Risk 2, 21 (2000), lower tail); NaN
  values are refused (since 0.12.0).
- `tail_statistics`: mean, standard deviation, `100*alpha`
  percentile and CVaR.
- `pass_fail(T, stop_mask, pass_mask, leak_max=0.09, pass_min=0.90)`:
  passes when the largest `T` in the stop band is at most
  `leak_max` and the mean `T` in the pass band is at least `pass_min`;
  `yield_fraction`: the fraction that pass.
- `evaluate_under_process(sampler, ...)`: scores a design with `K`
  fresh fabricated samples from any process or twin.
- New in 0.8.0 (example 18): `yield_interval(passed, confidence)`:
  the exact Clopper-Pearson confidence interval of a pass fraction
  (C. J. Clopper and E. S. Pearson, Biometrika 26, 404 (1934));
  `cvar_interval(values, alpha)`: a CVaR with its standard error and
  a large-sample confidence interval; `cvar_difference(values,
  baseline, alpha, paired=True)`: the same for the difference of two
  designs' CVaRs.

**Design and robust design** (`fabtwin.design`, `fabtwin.robust`)

- `DesignBox(n_layers, t_lo, t_hi, n_lo, n_hi)`: each bound a
  number or one value per layer; equal bounds freeze a parameter;
  `DesignBox.thickness_only(n_layers, t_lo, t_hi, n_fixed)`;
  `sample`, `clip`.
- `inverse_design`: random probes then gradient ascent (query budget
  `n_probe + 2 * n_seed * n_iter`); `adam_ascent`: the ascent from
  one start; `random_search`: the equal-budget random baseline.
- `needle_design` (returns `NeedleResult`; new in 0.14.0): needle
  optimization, which also chooses the number of layers and their
  materials from a fixed set; `needle_function`: the derivative of the
  merit for a needle inserted at each depth (example 26).
- `robustify`: CVaR (or mean minus `beta` standard deviations)
  ascent through a `GaussianTwin` (or a `TwinEnsemble`) and the exact
  optics; `estimator="sort"` (default, the paper's) or `"ru"`
  (Rockafellar-Uryasev: unbiased gradient of an objective whose
  maximum over the threshold is the CVaR; new in 0.7.0);
  `cvar_objective_and_grad` and `ru_objective_and_grad`: the two
  objectives and their exact gradients for a fixed batch of random
  draws; `TwinEnsemble(x, n_members)`: Gaussian twins refitted on
  bootstrap resamples of the runs. Fabricated thicknesses are
  clipped to `[0.5 t_lo, 2 t_hi]` and indices to
  `[n_lo - 0.2, n_hi + 0.2]` inside the objective.

**Your data and how good the twin is** (`fabtwin.data`,
`fabtwin.fidelity`)

- `save_traces_csv`, `load_traces_csv`, `validate_traces` (example 4).
- New in 0.9.0: `load_spectrum_csv(path, wavelength_unit,
  value_unit, column=1)`: a measured spectrum from a
  spectrophotometer's text export, in micrometers and fractions
  (example 19).
- `moment_errors`: largest difference of the means, and the size
  (Frobenius norm: square root of the sum of squared entries) of the
  difference of the covariance matrices and of the correlation
  matrices, between two sets of error vectors.
- `distribution_distances`: differences in mean, lower percentile
  and CVaR between two sets of merit values, and the 1-D Wasserstein
  distance (from SciPy).
- `induced_merits`: the merit of one design under each error vector.
- `twin_fidelity_report`: `moment_errors` on the error vectors,
  plus the `distribution_distances` of the induced merits, averaged
  over a set of designs.
- New in 0.7.0: `energy_distance`; `drift_test(x_old, x_new)`: a
  permutation test of "same machine"; `novelty_pvalues(x_train,
  x_calib, x_new)`: conformal p-values for "this run is like the
  logged ones" (example 13).

**Reverse engineering** (`fabtwin.reverse`)

- `errors_from_spectrum` -> `SpectrumRecovery` (fields `dt_over_t`,
  `t_um`, `sigma`, `chi2`, `dof`, `condition_number`, `n_converged`;
  new in 0.8.0: `at_bound`, `chi2_pvalue`) (example 5).
- `errors_from_spectra(lam, measurements, ...)` -> `JointRecovery`
  (new in 0.7.0): several `Measurement(angle, pol, "T" or "R",
  values, sigma)` at once, thickness errors and, with `fit_index`,
  index errors, optionally a parametric bootstrap (example 14); new in
  0.8.0: fields `at_bound_t`, `at_bound_n`, `chi2_pvalue`.
- Both take `n_exit=` for a measured plate with its back face (new in
  0.8.0, example 17), and `sub_thickness_um=` for a plate that absorbs
  (new in 0.12.0, example 23; also `recovery_precision`). Both warn
  (`RuntimeWarning`, results unchanged)
  when an error sits on the edge of the search box, and, when the
  noise level is given, when the chi-square p-value is below 1e-6.
- New in 0.9.0: `recovery_precision(lam, measurements, recipe_t, n0,
  shape, fit_index=...)` -> `RecoveryPlan` (fields `sigma_t`,
  `sigma_n`, `covariance`, `correlation`, `names`,
  `condition_number`, `n_values`, `n_unknowns`): the uncertainties a
  planned set of measurements would give, before measuring (example
  20).

**Monitoring a run** (`fabtwin.monitor`, new in 0.10.0)

- `monitoring_plan(lam_mon_um, recipe_t_um, n_layers, n_inc=1.0,
  n_sub=1.52, quantity="T", sigma_signal=None, theta0_rad=0.0,
  pol="s", n_exit=None)` -> `MonitoringPlan` (fields `order`,
  `start`, `cutoff`, `slope`, `turning_points`, `slope_ratio`,
  `sigma_t`, `rel_sigma_t`, `nonlinearity`, `curves`; method
  `worst_rel_sigma_t()`): the level-monitoring plan of a recipe at one
  monitor wavelength (example 21 and the monitoring tutorial).
- New in 0.11.0: `monitoring_errors(lam_mon_um, recipe_t_um, n_layers,
  sigma_signal, n_inc=1.0, n_sub=1.52, quantity="T", theta0_rad=0.0,
  pol="s", n_exit=None, signal_offset=0.0, max_nonlinearity=0.1)` ->
  `MonitoringErrors` (fields `sensitivity`, `propagation`, `mean_t`,
  `covariance`, `sigma_t`, `correlation`, `rel_mean_t`,
  `rel_sigma_t`, `rel_covariance`, `sigma_t_independent`,
  `nonlinearity`, `order`; method `twin()`): the thickness errors of a
  whole level-monitored run to first order, each layer's errors
  carried into the stops of the layers after it.
  `simulate_monitored_runs(lam_mon_um, recipe_t_um, n_layers,
  sigma_signal=None, n_runs=None, seed=0, noise=None, ...,
  signal_offset=0.0)` -> `(n_runs, N)` deposited thicknesses: the same
  runs simulated layer by layer, without the linearization (example 22
  and the tutorial on a whole monitored run). New in 0.12.0: in both,
  `signal_offset` may be one value per stop, for a drifting monitor.
- New in 0.13.0: `monitoring_errors(..., index_mean=None,
  index_cov=None)` and `simulate_monitored_runs(...,
  index_errors=None)` take errors of the deposited layer indices and
  carry them into the thickness errors (new fields `index_mean`,
  `index_covariance`, `index_sensitivity`, `index_propagation`,
  `cross_covariance`; `twin(index_shape=1.0)` then carries the index
  errors too; example 24); and `sub_thickness_um=` in all three
  monitoring functions, for a plate that absorbs (example 25).

**Planning** (`fabtwin.lab`)

- `design_recipes` (with `refine=True`, new in 0.7.0),
  `maximin_distance`, `runs_for_twin_mean` (examples 6 and 16).

**Correcting a run** (`fabtwin.correct`, new in 0.7.0)

- `reoptimize_remaining`: re-design the layers not yet deposited,
  given the measured ones; `first="substrate"` (default) or
  `"incidence"` says which end was grown first (example 15).

**Conformal prediction** (`fabtwin.conformal`)

- `conformal_quantile`, `conformal_interval`,
  `conformal_coverage_exact` (example 7); new in 0.7.0:
  `mondrian_quantiles` (one guarantee per group, for example per
  recipe) and `AdaptiveConformal` (for a drifting process; example
  13).

**Learned twin** (`fabtwin.twin_jax`, needs `[twin]`)

- `FabTwinConfig`: layer count, box (plain numbers, strictly
  increasing), latent size (the number of random inputs the network
  turns into one error vector), hidden-layer sizes, and `out_scale`, the
  largest error the generator can output (0.30 by default).
- `train_wgan`: trains the conditional WGAN-GP (Gulrajani et al.,
  NeurIPS 2017) with an extra penalty matching means and covariances;
  the optional `tail` argument adds the paper's physics-in-the-loop
  calibration of the worst merit losses. The module docstring reports
  the paper's finding that this calibration helps only when traces
  are scarce.
- `sample_twin`, `robustify_gan` (CVaR ascent through the generator
  and the JAX optics together; the paper's Stage 2).
- `transmittance_jax`, `merit_jax`: the optics in JAX, normal
  incidence, lossless (complex inputs are refused since 0.12.0);
  `norm_recipe`, `init_models`, `gen_forward`: building
  blocks; `HAVE_JAX`: whether JAX could be imported.
