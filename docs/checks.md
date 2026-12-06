# How the results are checked

227 automated tests run on every change, on Python 3.10, 3.11, 3.12,
3.13 and 3.14 with the `[test,twin]` extras, and once more on Python
3.10 with the oldest versions `pyproject.toml` allows (NumPy 1.26.0,
SciPy 1.11.0, JAX 0.4.30, optax 0.2.0; tmm 0.1.8 for the reference
check). Without JAX, 10 of the tests do not run (pytest reports the 6
in `test_twin_jax.py` as one skipped module, plus 4 others). Numerical
checks compare against a closed-form answer, an independent code, or
a second calculation; none compares against a number stored from an
earlier run. Checks of random processes use fixed seeds and
statistical tolerances. The main checks:

**Optics**

- A bare interface (substrate with no layers) gives exactly the
  textbook Fresnel transmittance `4 n_sub / (1 + n_sub)^2`; a
  half-wave layer is invisible and a quarter-wave anti-reflection
  layer gives `T = 1`, both to 1e-14.
- `R + T = 1` to 1e-12 on random 20-layer non-absorbing stacks;
  absorbing layers absorb (`R + T < 1`); gain is refused.
- At 40 degrees, s and p reflectance match the Fresnel formulas to
  1e-14; at the Brewster angle (the angle at which p-polarized light
  is not reflected at all) p reflectance is below 1e-30; at normal
  incidence s and p transmittance are identical.
- Agreement with the independent `tmm` package (S. J. Byrnes,
  arXiv:1603.02720) to 1e-12 on random 8-layer stacks.
- `(HL)^p` quarter-wave mirrors match the textbook closed form
  `R = ((1 - Y)/(1 + Y))^2`, `Y = (nH/nL)^(2p) n_sub`, to 1e-12 for
  p = 1, 3, 6, also through `weights_from_reflectance`.
- For absorbing stacks, `weights_from_reflectance` is off by exactly
  `-w_R . A` (to 1e-12), where `A` is the absorbed fraction.
- The Sellmeier engine equals the formula evaluated directly (no
  difference); a table sampled from the Malitson formula reproduces
  its nodes to 1e-15 and the formula between nodes to 1e-6.

**Gradients**

- The adjoint's `T` equals the optics module's to 1e-13.
- Against central finite differences on a random 20-layer stack: median
  relative error below 1e-8, largest below 1e-6 (the paper reports a
  median near 1e-10 for its JAX version). With per-layer dispersion on
  a two-material stack: median below 1e-7, largest below 1e-5. With a
  tabulated material and a user-defined Sellmeier material, each
  derivative checked has a relative error below 1e-6.
- At the quarter-wave anti-reflection optimum both derivatives are
  below 1e-12.
- JAX automatic differentiation equals the hand adjoint to 1e-12, and
  the JAX optics equal the NumPy optics to 1e-12.
- Complex dispersion shapes, substrate or incidence indices are
  refused (new in 0.6.1).

**Process and twins**

- With the random parts off, the reference process equals its closed
  form exactly.
- Over 4000 runs, the thickness noise has standard deviation within
  0.002 of `sig_t` and neighbor correlation within 0.05 of `rho`;
  over 20000 runs, the mean index is within 2e-3 of the noise-free
  value and the index noise is right-skewed, and the particle-defect
  rate is within 0.006 of `p_flake`.
- Errors extracted from traces and applied back reproduce the traces
  to 1e-15.
- A `GaussianTwin` fitted to 60000 samples recovers the true mean to
  3e-4 and covariance to 5e-6.

**Design and robust design**

- On a one-layer anti-reflection problem, `inverse_design` finds the
  closed-form optimum: merit within 1e-10 of 1, thickness and index
  within 1e-6.
- On an 8-layer notch it beats random search that is given one merit
  evaluation for every probe and every gradient step of
  `inverse_design` (`n_probe + n_seed * n_iter` evaluations).
- The exact CVaR gradient of `cvar_objective_and_grad` (fixed random
  draws) matches finite differences to a relative 1e-6, as does the
  mean-minus-deviation version.
- `robustify` raises the CVaR measured under the twin it used; on the
  two-material platform and with frozen indices, it does not lower it
  (tolerance 1e-6).
- With frozen indices, `inverse_design` and `robustify` return the
  frozen values unchanged (exact equality).

**Data, fidelity, reverse engineering, planning, conformal**

- The CSV trace file round-trips exactly; five kinds of malformed file
  are refused; a unit mix-up is flagged, not dropped.
- Every fidelity distance is exactly zero between a sample and itself;
  W1 equals SciPy's value exactly; a mean-shifted twin scores worse
  than a fitted one.
- Spectrum recovery without noise returns the true errors to 1e-6,
  and a perfect deposition to 1e-8. With seeded 0.2 % noise (example
  5), every recovered error is within 4 reported standard deviations
  of the truth and chi2 is between 0.5 and 1.7 times the degrees of
  freedom (one seeded case).
- Every `design_recipes` pick is re-derived independently (to 1e-12);
  the frozen index does not change the chosen thicknesses.
- `runs_for_twin_mean` returns the smallest sufficient `M` (checked on
  both sides of the target); over 60 simulated calibrations of 40
  runs, the scatter of the estimated mean matches the predicted
  standard error within 35 % for the largest component.
- `conformal_quantile` equals the rank formula exactly. In 4000
  simulated trials (n = 39, alpha = 0.1) the coverage is within 4
  standard errors of the exact value, and on the reference process
  400 fresh runs reach at least `1 - alpha` minus 4 standard errors.

**Gradients at any angle, with absorption; other merits (0.7.0)**

- The forward optics agree with the independent `tmm` package to
  1e-12 on 200 random stacks: absorbing and lossless layers, s and p,
  angles up to 86 degrees, incidence media of index 1, 1.52 and 2, lossless and
  absorbing substrates, including cases beyond the critical angle
  (0.6.1 failed some of these; see Corrections).
- `stack_rta_and_grads` equals the original adjoint at normal
  incidence to 1e-12 (relative); all its derivatives (thickness, `n`,
  `k`; for `R`, `T` and `A`) match central finite differences of the
  forward optics on 40 random stacks with absorption, oblique angles,
  s, p and unpolarized light, to a relative 1e-7 (plus an absolute
  1e-8 for round-off); for the `k` of a non-absorbing layer the
  difference can only be one-sided (k cannot go negative) and the
  tolerance is 1e-4. The derivatives of `T` for one absorbing
  three-layer stack at 40 degrees (s) equal automatic differentiation
  of a separate JAX implementation to a relative 1e-10.
- The gradients of every merit (`LinearMerit` on `R` and on `A`,
  `TargetMerit`, `SpecMarginMerit`, `FunctionMerit`) through a
  three-angle absorbing model match finite differences to a relative
  1e-6; `LinearMerit` on `T` at normal incidence equals the original
  path: the merit to 1e-13, its gradient to a relative 1e-11.
- On 3000 random spectra `SpecMarginMerit` never exceeds the true
  margins, and every spectrum with `J > 0` passes `pass_fail`.
- A 45-degree, unpolarized, absorbing bandpass design by
  `inverse_design(model=)` is not beaten by random search with the
  same number of merit evaluations.

**Robust design (0.7.0)**

- `ru_objective_and_grad` equals its formula (to 1e-14) and its
  gradient matches finite differences (relative 1e-5); when `alpha K`
  is a whole number, its maximum over the threshold is the CVaR of the
  batch (1e-13); otherwise the two differ slightly, because `cvar`
  averages the `ceil(alpha K)` worst values.
- Averaging 20000 minibatch gradients with `K = 20` from one pool of
  6000 draws: the Rockafellar-Uryasev gradient agrees with the pool's
  own CVaR gradient (every component within 4 standard errors), while
  the sorting estimator is off by more than 6 standard errors (the
  bias the paper describes).
- `robustify(estimator="ru")`, with a Gaussian twin and with a
  `TwinEnsemble`, raises the CVaR measured on 400 fresh runs of the
  reference process; the default path and the model path give the
  same objective and gradient (1e-10).

**Drift, novelty, conformal (0.7.0)**

- `energy_distance` equals a direct pairwise computation (1e-10).
  `drift_test` at the 5 % level rejects at most 15 % of 40 same-machine
  comparisons, and detects a thickness-bias change from 2 % to 4 %
  with 30 runs each (p <= 0.01).
- `novelty_pvalues` on 300 runs of an unchanged process, with one
  seeded calibration set, satisfy `P(p <= u) <= u` within 3 binomial
  standard errors for u = 0.05, 0.1, 0.2 (the guarantee is on average
  over calibration sets; one set adds its own spread), and
  runs with an unseen 20 % layer error get the smallest possible
  p-value.
- `mondrian_quantiles` covers each of two groups at the exact rate
  (1500 trials, within 4 standard errors); `AdaptiveConformal` meets
  its long-run bound at every one of 3000 steps of a drifting sequence
  and ends within 0.02 of the target, where a fixed band misses more
  than 30 % of runs.

**Joint recovery, correction, calibration design (0.7.0)**

- `errors_from_spectra` recovers thickness and index errors from
  noise-free spectra at 0, 45 and 60 degrees to 1e-6; it refuses one
  normal-incidence spectrum, and also normal-incidence `T` plus `R`
  (which carry the same information for a lossless stack); with 0.2 %
  noise every error is within 4 error bars, chi2/dof is between 0.8
  and 1.25, and the bootstrap spread is within a factor 2 of the
  linear error bars. With thicknesses only it reproduces
  `errors_from_spectrum` (1e-8).
- `GaussianTwin.conditional` equals the closed-form conditional
  (1e-12); its measured components stay fixed; a regression over
  200000 joint draws recovers the same coefficients (within 0.02).
- `reoptimize_remaining` without a twin never lowers the nominal
  merit given the measured layers; with or without one it never
  changes the measured layers, in both deposition orders; on the
  reference process the corrected runs end up better on average than
  the same runs uncorrected, with and without a twin. The conditioned
  twin reproduces the measured layers to 1e-15.
- `design_recipes(refine=True)` is never worse than the greedy design
  and is more than 20 % better in the tested three-layer case; the
  default is unchanged.

**Thick substrate with a back face (0.8.0)**

- `stack_rt(..., n_exit=)` agrees with the incoherent solver of the
  independent `tmm` package (`inc_tmm`: coherent layers, a 1 mm
  incoherent substrate, a semi-infinite exit medium) to 1e-12 on 150
  random stacks: absorbing and lossless layers, s, p and unpolarized
  light, angles up to 1.4 rad (80 degrees), incidence and exit media of index 1
  and 1.33; and on a dispersive fused-silica substrate given as an
  array.
- A bare plate gives the textbook `T = 2n/(n^2+1)` and
  `R = 2R1/(1+R1)` (`R1` the single-face reflectance), and an ideal
  quarter-wave anti-reflection coating on the front leaves
  `T = 1 - R1`, all to 1e-14; `R + T = 1` for non-absorbing plates
  at 0.9 rad (52 degrees) in every polarization (1e-14).
- Every derivative of `stack_rta_and_grads(..., n_exit=)` (`R`, `T`,
  `A` with respect to thickness, `n` and `k`) matches central finite
  differences of the forward optics on 12 random absorbing stacks
  (relative 1e-7 plus absolute 1e-8); `OpticalModel(n_exit=)` spectra
  equal `stack_rt` to 1e-13, and its merit gradient matches finite
  differences (relative 1e-7).
- From a plate spectrum computed by `tmm.inc_tmm`,
  `errors_from_spectrum(n_exit=1.0)` recovers the thickness errors to
  1e-6, and `errors_from_spectra` agrees with it (1e-8); thickness and
  index errors together, from five noise-free plate spectra at 0, 45
  and 60 degrees, to 1e-6. With 0.2 % noise and the back face ignored,
  the recovered errors are wrong (at least one more than 4 error bars
  from the truth) and the chi-square p-value is below 1e-6 with a
  warning; with the back face, no warning, p above 1e-3, and every
  error within 4 error bars.
- The p-value equals the closed-form chi-square tail for an even
  number of degrees of freedom (1e-12); an error forced beyond the
  search box is flagged and warned about, for that layer only.
- With `n_exit` left out, `stack_rt` and `stack_rta_and_grads` give
  the same numbers as 0.7.0, bit for bit (checked on 300 random cases
  when this release was made; not a stored test).

**Confidence intervals (0.8.0)**

- `yield_interval`: the bounds solve the binomial tail equations
  (summed directly, 1e-10) for several `(k, n)`; the end cases equal
  the closed forms `1 - (a/2)^(1/n)` and `(a/2)^(1/n)` (1e-12); the
  exact coverage, summed over all outcomes for 199 true yields at
  `n = 25`, is never below the confidence level.
- `cvar_interval`: on 200000 normal draws the standard error matches
  the closed-form value for a normal distribution within 2 %; over
  2000 simulated samples of 400 draws (40 in the tail) the mean
  standard error matches the scatter of the estimates within 6 %, and
  the 95 % interval covers the true CVaR in between 91 % and 97 % of
  them (93.2 % in the seeded run). With 200 draws (20 in the tail, the
  smallest `min_tail` allows) the mean standard error is within 10 %
  of the scatter and the coverage between 88 % and 96 % (91.1 % in the
  seeded run). When `alpha K` is a whole number, the linearization
  reproduces the estimate (1e-12).
- `cvar_difference`: for two correlated merits (correlation 0.9,
  2000 simulated paired samples) the paired standard error matches the
  scatter of the estimated differences within 6 % and the 95 %
  interval covers the truth in 92 % to 97 % of them; the unpaired
  standard error is the root-sum-square of the two (1e-12).

**Lab data, measurement planning and the 0.9.0 fixes**

- The tail count `ceil(alpha K)` and the conformal rank
  `ceil((n + 1)(1 - alpha))` equal exact rational arithmetic for every
  `alpha` from 0.01 to 0.99 in steps of 0.01 and every `K` and `n` up
  to 400; `cvar` of 0, 1, ..., 99 at `alpha = 0.07` is the mean of the
  7 smallest values, 3.0; `cvar_objective_and_grad` (and so
  `robustify`) averages exactly the 7 worst of 100 draws; and the
  conformal quantile of the scores 1 to 149 at `alpha = 0.18` is 123.
- With no noise level and no degrees of freedom, the recovery
  functions return NaN uncertainties with a warning; with a noise
  level and one wavelength, the uncertainty equals the noise divided
  by a central finite difference of the forward optics (1e-6).
- `load_spectrum_csv`: files written by the test in an
  instrument-like layout (header, a scan from long to short
  wavelengths, trailing commas, a metadata block; also tab-, space- and
  semicolon-separated, with a byte-order mark) come back with exactly
  the known unit conversions; twelve kinds of unreadable file or
  contradictory unit are refused; a coated plate written in nm and %T
  and read back gives its thickness errors to 1e-6.
- `recovery_precision`: its covariance equals the one built from a
  Jacobian by central finite differences of the forward optics
  `stack_rt` (relative 1e-5; three measurements, index errors fitted
  for two layers, with and without a back face); for one layer it
  equals the closed form `sigma / sqrt(sum (dT/dx)^2)` (1e-6); over
  200 simulated spectra with 0.1 % noise, the scatter of the errors
  recovered by `errors_from_spectrum` is within 20 % of the prediction
  (observed within 7 %), and the uncertainties the fits report agree
  with it within 2 %; at the recipe it equals the uncertainties
  `errors_from_spectra` reports (1e-6); and an invisible combination
  (two touching layers of one index) is refused, naming both layers.
- `__version__` equals the version in `pyproject.toml` and
  `CITATION.cff`.

**Monitoring, opaque layers, speed and the 0.10.0 fixes**

- `monitoring_plan`: for one layer on a substrate, the monitor curve
  equals the closed form
  `T = 4 n0 ns / ((n0 + ns)^2 cos^2 d + (n0 ns / n1 + n1)^2 sin^2 d)`
  (1e-13) and the slope its derivative (relative 1e-10), and the
  number of turning points is the number of multiples of a quarter
  wave inside the layer; the cut-off values equal the transmittance or
  reflectance of each partial stack computed separately with
  `stack_rt` (1e-13, also at an angle, in reflection and with a back
  face), each layer starts where the one before it stopped, and the
  slopes match central finite differences of `stack_rt` (relative
  1e-7); a quarter-wave stack monitored at its design wavelength ends
  every layer on a turning point and is refused; over 400 simulated
  stops per layer (signal = cut-off minus noise, solved by root
  finding on `stack_rt`), the scatter of the thicknesses matches the
  predicted `sigma_t` within 12 % (observed within 6 %).
- Opaque layers: 10, 20 and 200 um of a metal (`n = 1 + 6i`) give the
  Fresnel reflectance of the metal, `R = 0.9`, and `T = 0`, in s, p
  and unpolarized light (1e-12); the derivatives of `R` with respect to
  the metal's `n` and `k` equal the derivatives of the Fresnel formula
  (1e-12); a coated opaque metal agrees with the `tmm` package
  (1e-12); 70 um of air between two glass blocks at 60 degrees
  reflects totally (`R = 1`, 1e-12). Below the switching point the
  results are the 0.9.1 ones, bit for bit; just above it they agree
  with the 0.9.1 arithmetic to 1e-13 (`R`) and 1e-11 (`T`).
- `robustify`, `cvar_objective_and_grad` and `ru_objective_and_grad`
  (without `model=`) return the same numbers as 0.9.1 up to rounding:
  the tests compare the batched draws with the 0.9.1 per-draw loop on
  25 random cases, to 1e-12 of the largest value. On the development
  machine they agree bit for bit. On one GitHub test machine the last
  digits differed once, so 0.10.1 no longer asks for bit-for-bit
  equality.
- The conformal rank is never 0, against exact rational arithmetic for
  `alpha = 1 - 10^-k`, `k = 1 ... 15`.
- Both tutorials print what is shown above (to the last printed
  digit), and their results pass checks of their own: simulated
  scatter against prediction within 4 standard errors, and the
  recovered bias within 3 standard errors of the hidden one.

**Whole monitored runs, band edges, ties and speed (0.11.0)**

- `simulate_monitored_runs`: for one layer on a substrate, the stop
  for a given signal error equals the closed form above solved for the
  thickness by hand (`sin^2 d = (4 n0 ns / T - (n0 + ns)^2) /
  ((n0 ns / n1 + n1)^2 - (n0 + ns)^2)`, on the branch of the recipe;
  1e-13 um); for four layers, every simulated run equals an independent
  simulation with SciPy's `brentq` on `stack_rt`, layer by layer
  (1e-12 um), with and without an offset; with no noise every layer
  ends at its recipe thickness (1e-14 um).
- `monitoring_errors`: for one layer, the sensitivity equals the
  derivative of the closed form (relative 1e-12); the propagation
  matrix equals central finite differences of the simulated run with
  respect to the noise at each stop (relative 1e-6), and the matrix of
  sensitivities is upper triangular; the per-layer errors equal those
  of `monitoring_plan` (1e-12); an offset of 1e-5 moves the simulated
  layers as predicted (relative 1e-3, the size of the second-order
  term); over 2000 simulated runs the standard deviations agree with
  the prediction within 6 % and the correlations within 0.08 (about 4
  standard errors each); and the twin has exactly the predicted
  covariance, with zero index errors.
- Band edges: on 5 nm grids, the stop and pass bands of `notch_weights`
  and `bandpass_weights` equal the bands counted on the integer grid
  index, edges included; on 200 random grids with no point near an
  edge, the weights equal the 0.10.1 formula exactly.
- `drift_test`: for two groups far apart, where only the observed split
  (and its swap) reaches the observed statistic (all other splits are
  enumerated and are at least 10 % smaller), the p-value equals
  `(1 + number of permutations giving those splits) / (1 + n_perm)`,
  counted from the index sets alone, with no floating point; under the
  null with 3 + 3 runs, 60 seeded data sets never give a p-value below
  0.06 (the exact minimum is 0.1).
- The batched forward solver equals one `transmittance` call per
  design on 30 random cases (1 to 20 layers, shared and per-layer
  dispersion, absorbing layers, several chunks per call), and
  `evaluate_under_process`, `induced_merits`, `random_search` and
  `inverse_design` equal their 0.10.1 per-design loops, kept in the
  tests, all to 1e-12 of the largest value.
- The third tutorial prints what is shown above and passes its own
  checks: no layer's whole-run error below its error alone, simulated
  scatter within 4 standard errors plus 5 % of the prediction, the
  twin's CVaR within 3e-5 of the simulated runs', and a paired
  interval that excludes zero.

**Absorbing plates, a drifting monitor and the 0.12.0 fixes**

- An absorbing thick substrate (`sub_thickness_um`) agrees with the
  incoherent solver `inc_tmm` of the independent `tmm` package, with
  the substrate as an absorbing incoherent layer, to 1e-12 on 200
  random plates: absorbing and lossless layers, s, p and unpolarized
  light, angles up to 80 degrees, `k` of the substrate from 1e-8 to
  1e-3 and thicknesses from 0.1 to 3 mm (single-pass power from about
  1e-4 to 1), incidence and exit media of index 1 and 1.33; and on a
  dispersive absorbing substrate given as an array.
- A bare absorbing plate at normal incidence equals the closed form
  `T = Tf Tb tau / (1 - R1^2 tau^2)`,
  `R = R1 + Tf Tb R1 tau^2 / (1 - R1^2 tau^2)`, with
  `R1 = |(n - 1)/(n + 1)|^2`, `Tf = 4 Re(n) / |1 + n|^2`,
  `Tb = 4 |n|^2 / (Re(n) |1 + n|^2)` and `tau = exp(-4 pi k d / lam)`,
  to 1e-14 in s, p and unpolarized light; for `k` going to 0 it goes to
  the lossless `2n/(n^2+1)`; for a lossless substrate the thickness
  changes nothing (exact equality).
- Every derivative of `stack_rta_and_grads` on an absorbing plate
  (`R`, `T`, `A` with respect to thickness, `n` and `k`) matches
  central finite differences of the forward optics on 12 random stacks
  (relative 1e-7 plus absolute 1e-8); `OpticalModel(sub_thickness_um=)`
  spectra equal `stack_rt` (1e-13) and its merit gradient matches
  finite differences (relative 1e-7).
- From a plate spectrum computed by `tmm.inc_tmm` (1 mm, `k = 2e-5`),
  `errors_from_spectrum` recovers the thickness errors to 1e-6 and
  `errors_from_spectra` agrees with it (1e-8); with 0.2 % noise every
  error is within 4 error bars, `recovery_precision` equals the
  uncertainties the fit reports (relative 1e-6), and the same fit with
  the absorption left out is flagged by the chi-square check.
- With one offset per stop, simulated monitored runs equal an
  independent simulation with SciPy's `brentq` on `stack_rt` (1e-12
  um); offsets of size 1e-5 move the layers by `G o` (relative 1e-3,
  the size of the second-order term); an array of equal offsets gives
  exactly what the number gives.
- The four fixes (see [Corrections](#corrections-in-earlier-versions))
  each have a test that fails on 0.11.0: an absorbing incidence medium
  agrees with the coherent solver `coh_tmm` of the `tmm` package to
  1e-12 on 100 random stacks at normal incidence; `cvar` refuses a NaN;
  the diagonal twin's variances equal the unbiased `(a - b)^2 / 2` of
  two runs (relative 1e-12) and the full twin's diagonal; the JAX
  solver refuses complex inputs, also inside `robustify_gan`.

**Index errors in monitored runs, absorbing plates in monitoring,
faster model scoring and the 0.13.0 fixes**

- Index errors, one layer: a layer deposited with index `n1 + dn` and
  stopped at the recipe's cut-off stops where the closed form above,
  solved by hand with index `n1 + dn`, says (1e-13 um; measured 7e-16),
  and the sensitivity to the index equals the derivative of the closed
  form, written out by hand (relative 1e-11; measured 8e-16).
- Index errors, four layers: every simulated run with its own index
  errors, noise and a drifting offset equals brentq on `stack_rt`,
  layer by layer (1e-12 um; measured 1.3e-15 um); `G B` equals central
  finite differences of the simulated runs with respect to each index
  (relative 1e-6; measured 1.3e-10); a mean index error of size 1e-5
  moves the simulated layers by `G B mu` (relative 1e-3; measured
  2e-4); with zero index errors every result is that of 0.12.0, bit for
  bit. Over 4000 simulated runs with correlated index errors and signal
  noise the standard deviations agree with the prediction within 6 %
  (measured 1.6 %), the correlations within 0.08 (measured 0.014), the
  correlations between thickness and index errors within 0.08
  (measured 0.023), and the means within 4 standard errors. The twin
  has exactly the predicted blocks, and a layer whose index does not
  vary keeps exactly its mean.
- Monitoring through an absorbing plate (1 mm, `k = 1e-5`): the
  cut-offs equal the transmittance of each partial stack from
  `tmm.inc_tmm` (1e-12; measured 8e-16), the slopes central differences
  of `stack_rt` (relative 1e-7; measured 6.5e-9), the simulated runs
  brentq on `stack_rt` (1e-12 um; measured 1.4e-15 um), and the
  propagation matrix central differences of the simulated runs
  (relative 1e-6; measured 6.5e-9).
- Scoring with `model=`: on 30 random cases (every kind of merit, up
  to three conditions, absorbing layers, absorbing plates, small
  chunks) the batched merits and gradients equal one
  `model_merit_and_grad` call per design (1e-12 of the largest value;
  measured 0, the same arithmetic), and `evaluate_under_process`,
  `induced_merits`, `random_search`, the probes of `inverse_design`
  and the draws of `cvar_objective_and_grad` and
  `ru_objective_and_grad` equal the per-design loops of 0.12.0, kept in
  the tests (measured at most 5e-16).
- The five fixes (see [Corrections](#corrections-in-earlier-versions))
  each have a test that fails on 0.12.0: negative thicknesses and
  wavelengths are refused, while a layer of zero thickness changes
  nothing (1e-15); the two noise-free spectra that 0.12.0 fitted with a
  negative thickness or refused now give the true errors (1e-6;
  measured 1.4e-11); `alpha` outside (0, 1] and empty batches are
  refused, and at `alpha = 1` the gradient is the central difference
  of the value (relative 1e-6; measured 8.5e-9); a monitoring twin
  conditioned on its index errors equals the twin conditioned on the
  thicknesses alone (1e-12; measured 3e-15), and `reoptimize_remaining`
  runs with it; and `beta_t <= -1` is refused.

**Needle optimization (0.14.0)**

- `needle_function`: each of 9 needle derivatives (every third of 27)
  equals the derivative of the merit with a thin needle actually
  inserted (one-sided differences at 0.01 and 0.02 nm of needle thickness,
  extrapolated to zero) to 1e-6.
- One wavelength, a material of index sqrt(n_sub) offered: the design
  is one layer of an odd number of quarter waves (to 1e-5), T = 1 to
  1e-12, and no needle is inserted.
- Broadband antireflection on glass (420 to 680 nm, indices 2.35 and
  1.46): from one 0.4 um low-index layer the needles build a needle-
  optimal 7-layer coating with a mean reflectance below 0.12 % (the
  example: 0.109 %), the merit rising at every step; the best single
  layer leaves more than 2.5 % (2.88 %); `inverse_design` with the same
  7-layer order and its default budget ends lower (0.885 % with seed
  0). Done once outside the test suite: the best of 5 seeds of
  `inverse_design` reached 0.136 %, and the best of 300 L-BFGS-B
  searches from random thicknesses 0.219 %.
- The merit and needle derivatives through `model=` (a linear merit at
  normal incidence) equal the linear path's to 1e-12 and 1e-10; at two
  angles in unpolarized light the method runs within `max_layers`
  and beats the single layer.

**Learned twin** (`[twin]` extra): the moment penalty is exactly zero
for identical batches; short training runs finish with finite losses;
samples stay within `out_scale`; the CVaR gradient through the
generator matches finite differences to a relative 1e-5;
`robustify_gan` stays in the box. These tests check that the machinery
works, not how good a trained twin is.

## Corrections in earlier versions

**0.13.0 fixed three wrong answers and two failures.** None of them
changes a README example or a tutorial.

- *Negative thicknesses and wavelengths.* The optics accepted them.
  For an absorbing layer a negative thickness (or a negative
  wavelength) makes the layer amplify the light: 0.05 um of
  `2.0 + 0.3i` on 1.5, entered as -0.05 um, gave `T = 1.208` at
  0.5 um. Such inputs, and non-finite ones, are now refused.
- *Negative thicknesses from the spectrum fits.* The search box of
  `errors_from_spectrum` and `errors_from_spectra` is +/- 2
  `max_error`, so with `max_error` of 0.5 or more the fit could pass
  through zero thickness. For three layers of 0.124, 0.135 and
  0.064 um (indices 1.46, 2.1, 1.46 on 1.5) made with relative errors
  (0.289, 0.206, -0.902) and measured without noise, `max_error=1.0`
  and `seed=1` gave (0.289, 0.201, -1.097), a last layer of -0.006 um;
  another case was refused as non-unique although only one answer has
  positive thicknesses. The relative thickness errors are now bounded
  below by -0.999, and both cases give the true errors.
- *A tail fraction outside (0, 1] in robust design.*
  `cvar_objective_and_grad` and `robustify` accepted any `alpha`. With
  `alpha = 1.5` the value was the mean of all draws but the gradient
  2/3 of its derivative; with `alpha <= 0` both used the single worst
  draw. With `K = 0`, `robustify` returned the start design unchanged
  after NaN objectives. These are now refused.
- *Conditioning the twin of a monitored run.* `MonitoringErrors.twin()`
  has index errors of zero variance, and conditioning it on them
  (as `reoptimize_remaining` does for the deposited layers) raised
  `LinAlgError`. Such components carry no information about the
  others; they are now fixed at the measured values and leave the rest
  unchanged.
- *A rate bias of -1 or below.* `DepositionProcess(beta_t=-1)`
  deposited zero thicknesses and `beta_t < -1` negative ones, without
  comment. Now refused.

**0.12.0 fixed four wrong answers.** None of them changes a README
example or a tutorial.

- *Light arriving from an absorbing medium.* `stack_rt` accepts an
  incidence medium `n_inc = n + i k`, but up to 0.11.0 it computed `T`
  with the formula for a lossless one, which understates `T` by the
  factor `Re(eta0)^2 / |eta0|^2` (`eta0` is `n_inc` at normal
  incidence). For 0.08 um of index 2.1 on 1.46 at 0.55 um, seen from a
  medium of `1.5 + 0.3i`, it gave `T = 0.875537`; the independent `tmm`
  package and 0.12.0 give 0.910558, the transmitted power divided by
  the power of the incident wave. `R` was right. Oblique incidence
  from an absorbing medium is now refused, as `tmm` refuses it. A
  lossless incidence medium gives the same numbers as before, bit for
  bit.
- *A NaN merit counted as the best device.* `cvar` sorts the values,
  and sorting puts NaN last, so a device whose merit could not be
  computed was left out of the worst tail: `cvar([nan, 1, 2, ..., 9],
  0.2)` gave 1.5, and `tail_statistics` showed that CVaR next to a NaN
  mean. A NaN is now refused.
- *The diagonal twin's variances.* `GaussianTwin(x, diagonal=True)`
  divided by the number of runs `M`, the full twin by `M - 1`, so the
  diagonal twin was not just the full twin without its correlations:
  its variances were smaller by `(M - 1) / M`, half as large for 2
  runs and 2.5 % smaller for 40. Both now divide by `M - 1`.
- *Absorbing values in the JAX solver.* `transmittance_jax` (used by
  `merit_jax`, `robustify_gan` and `train_wgan`) is written for
  lossless stacks and uses the indices as given, without the
  conjugation `fabtwin.tmm` applies to `n + i k`, but it did not refuse
  complex values. For three layers of index 2.0 and 0.06 um on a
  substrate of `1.5 + 0.2i`, it gave `T = 0.8249` at 0.45 um instead
  of 0.7867, and for absorbing layers `T` above 1. Complex inputs are
  now refused, as the hand adjoint has refused them since 0.6.1.

**0.11.0 fixed two wrong answers.**

- *A band edge on the wavelength grid.* `notch_weights` and
  `bandpass_weights` compute the band edges, such as `c + h`, in
  binary floating point, and an edge can land just inside a grid
  point that lies exactly on it in decimal. Up to 0.10.1 such a point
  was dropped from the band. `0.5325 + 0.0125` is `0.5449999999999999`,
  so on a 5 nm grid from 0.45 um the stop band [0.52, 0.545] of README
  example 11 had 5 points instead of 6 (0.545 was missing, while the
  example's own mask included it), and `notch_weights(lam, 0.55, 0.02,
  0.01)` on a 5 nm grid from 0.40 um left 0.58 out of the upper pass
  band but kept 0.52 in the lower one. A point within `1e-9` of the
  largest wavelength of an edge now counts as on it. Only grids with a
  point on an edge change; example 11 now prints 0.041 for the largest
  stop-band `T` at 0 degrees (0.042 before) and `J = 0.0447` (0.0446).
  No other README example or tutorial changes.
- *Too small a p-value from `drift_test` with few runs.* A permutation
  that gives the observed split of the runs again (or swaps the two
  groups when they have equal sizes) has exactly the observed
  statistic, and the permutation p-value must count it. Recomputed
  from reordered rows, the statistic can come out a few units of the
  last digit smaller, and 0.10.1 then did not count it. With few runs
  this matters: for 2 + 2 well-separated runs (data seed 1 in the
  tests) `drift_test` gave `p = 0.036`, although with 4 runs no
  p-value below 1/3 is possible, and it now gives 0.315; for 3 + 3
  runs, 0.082 instead of 0.103; under the null hypothesis with 3 + 3
  runs, one of 60 seeded data sets gave 0.046, below the exact
  minimum of 0.1. A permuted statistic less than `1e-9` times the
  mean distance between the runs below the observed one now counts as
  a tie. With tens of runs per
  group a repeated split is very unlikely, and README example 13 prints
  the same as before.

**0.10.0 fixed two wrong answers at extreme but valid inputs.**

- *NaN for an opaque layer.* In a strongly absorbing layer (a thick
  metal), or a thick layer in which the light only decays (beyond the
  critical angle), the numbers inside the transfer-matrix calculation
  grow exponentially with thickness, like `exp(m)`, where `m` is the
  sum over the layers of the imaginary part of the phase thickness (in
  size). Up to 0.9.1 they overflowed: `stack_rt`, `transmittance`,
  `reflectance` and `stack_rta_and_grads` returned NaN for `R` and `T`
  (and the derivatives) once `m` passed about 709, and printed
  overflow warnings from about 355. For example, 10 um of a metal with `n = 1 + 6i` at
  0.5 um under 0.1 um of index 1.46 on glass gave `R = NaN`; the
  independent `tmm` package and 0.10.0 give `R = 0.840580` and
  `T = 0`. When `m` is above 300, the calculation now scales each
  layer's matrix by `exp(-m_i)`, which leaves `R` unchanged and is
  undone exactly in `T`. Results with `m` up to 300 are unchanged, bit
  for bit.
- *The largest score instead of the smallest.* For `alpha` within
  about `1e-9 / (n + 1)` of 1, the conformal rank came out as 0, and
  rank 0 picked the last, largest score. `conformal_quantile` of the
  scores 1 to 10 at `alpha = 1 - 1e-12` gave 10.0 instead of 1.0, and
  `conformal_coverage_exact(10, 1 - 1e-12)` gave 0.0 instead of
  1/11. `AdaptiveConformal` can reach such an `alpha_t` on its own:
  after 60 runs scored 0 with `alpha = 0.25` and `gamma = 0.05`,
  `alpha_t` is 0.9999999999999984 (1 in exact arithmetic) and the
  half-width was 2.3250, the largest score in the window, instead of
  0.0. `mondrian_quantiles` was affected in the same way.

**0.9.0 fixed two silent wrong answers.**

- *One value too many in a tail or a conformal rank.* `cvar` averages
  the `ceil(alpha K)` smallest values, and the conformal functions use
  the rank `ceil((n + 1)(1 - alpha))`. In floating point, some of these
  products land just above a whole number (`0.07 * 100` is
  `7.000000000000001`), and 0.8.0 then rounded up one too far. So
  `cvar(np.arange(100.0), 0.07)` gave 3.5 (the mean of the 8 smallest)
  instead of 3.0 (the 7 smallest); `cvar_interval` on 400 draws at
  `alpha = 0.07` reported 29 tail draws instead of 28; and
  `conformal_quantile` of the scores 1 to 149 at `alpha = 0.18` gave
  124 instead of 123, with `conformal_coverage_exact(149, 0.18)` 0.8267
  instead of 0.82. The same count is used by `tail_statistics`,
  `cvar_objective_and_grad` and `robustify` (the default `"sort"`
  estimator), `robustify_gan`, `mondrian_quantiles` and
  `AdaptiveConformal`. Up to `K = 1000`, 141 pairs of `alpha` (in steps
  of 0.01) and `K` were affected for the tail, for example
  `alpha = 0.07` or `0.14`, and 577 for the conformal rank, for
  example `alpha = 0.18` or `0.41`; the common levels 0.05, 0.1, 0.2
  and 0.25 were not affected, and no README example changes.
- *An uncertainty with no noise behind it.* Without a noise level
  (`sigma_T`, or `Measurement.sigma`), the recovery functions scale the
  uncertainties by the misfit per degree of freedom. With as many
  measured values as unknowns there is no degree of freedom, and 0.8.0
  returned the unscaled value, which assumes a noise of 1 (100 % in
  `T`): for one layer (0.080 um of index 2.0 on 1.5) measured at one
  wavelength, `sigma = 7.400`. It is now NaN, with a warning, and the
  parametric bootstrap is refused in that case.

**0.7.0 fixed a wrong reflectance beyond the critical
angle.** Past the critical angle of a lossless medium (light arriving
from glass at a steep angle, for example) the wave in that medium
decays, and of the two square roots for `n cos(theta)` the solver must
take the decaying one. Versions up to 0.6.1 took the other one. This
matters only for a lossless substrate beyond its critical angle (for
a layer inside the stack either root gives the same result, and the
incidence medium never is beyond it). There `T = 0` either way; with
all layers lossless `R = 1` either way too, but when the stack
absorbs, `R` came out wrong: for glass (1.52) -> 100 nm of index 1.38 -> 80 nm of
2.1 + 0.05i -> air at 0.8 rad (s), 0.6.1 gave `R = 0.938`, the
independent `tmm` package and 0.7.0 give `0.888`. Below the critical
angle of every medium the results are unchanged, bit for bit (checked
on 286 random cases). The tests compared with `tmm` only at normal
incidence before; they now cover oblique, absorbing and
beyond-critical cases.

**0.6.1 closed a gap in the lossless check of the
gradient functions.** `transmittance_and_grads` and `merit_and_grad`
refused complex thicknesses and indices, but a complex dispersion
shape, a complex substrate index array, or a NumPy complex scalar
substrate or incidence index was silently converted to its real part
(NumPy printed only a `ComplexWarning`), so the returned `T` and
gradients belonged to a different, non-absorbing
stack than the one given. For example, for three layers of index 2.0
and thickness 0.06 um on an absorbing substrate of index `1.5 + 0.2i`
(given as an array), 0.6.0 returned `T = 0.807` at 0.45 um where the
forward optics give `T = 0.787`. The same applied to `inverse_design`,
`robustify` and `errors_from_spectrum`, which call these functions.
This affected only calls with such complex inputs, which are outside
the documented scope; they are now refused with a clear message. As
was already the case for thicknesses and indices, a complex-typed
array is refused even when its imaginary part is zero (for example
`.nk()` of a table without `k`); pass the real values (`.n()`)
instead. If
you passed `TabulatedMaterial.nk()` values or another complex
substrate to these functions, re-run with the forward optics
(`fabtwin.tmm`) instead.

The earlier README and CHANGELOG used "exact", "exactly" or "machine
precision" for several checks that the tests perform with a small
tolerance; the list above gives the tolerances the tests actually
use. The full history is in [CHANGELOG.md](../CHANGELOG.md).
