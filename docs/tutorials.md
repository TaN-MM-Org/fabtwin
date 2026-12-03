# Tutorials

The `examples/` directory has complete scripts that go from data to a
result with its uncertainty. Each uses only the package, generates its
"measured" data with fixed seeds, runs in under 30 seconds, and prints
what is shown below (also at the top of each script). A test runs each
one and checks the printed numbers.

**`examples/tutorial_monitoring.py`: choose the monitor wavelength.**
It designs the 8-layer notch filter of example 3, plans level
monitoring (0.1 % noise in `T`) at every wavelength from 0.40 to
0.80 um, and picks the one with the smallest worst-layer relative
thickness error. It then checks the predicted error of every layer
against 400 simulated noisy stops, each found by root finding on the
forward optics, not by the planner. Finally it compares the worst
10 % of the filter's merit (CVaR) under the thickness errors of the
best and of the worst usable wavelength, with confidence intervals.

```
design merit 0.7704
wavelengths that can monitor every layer: 14 of 41
best monitor wavelength 0.470 um: worst relative thickness error 0.0054
worst usable wavelength 0.730 um: worst relative thickness error 0.0506
layer  turning points  predicted sigma_t (nm)  simulated (nm)
    7               1                   0.265   0.256 +/- 0.009
    6               2                   0.206   0.209 +/- 0.007
    5               1                   0.167   0.172 +/- 0.006
    4               1                   0.087   0.086 +/- 0.003
    3               1                   0.154   0.156 +/- 0.006
    2               2                   0.306   0.310 +/- 0.011
    1               0                   0.164   0.170 +/- 0.006
    0               1                   0.059   0.058 +/- 0.002
CVaR(10 %) of the merit at 0.470 um: 0.76998 +/- 0.00001
CVaR(10 %) of the merit at 0.730 um: 0.76330 +/- 0.00025
difference 0.00668, 95 % interval 0.00621 to 0.00715
```

Only 14 of the 41 wavelengths can stop every layer reliably. The
simulated scatter agrees with the prediction within its standard
error for every layer. With these small errors the merit changes
little, but the best wavelength is still clearly better than the worst
usable one.

**`examples/tutorial_spectra_to_twin.py`: from measured spectra to a
model of the machine.** It first compares measurement plans with
`recovery_precision`: one normal-incidence spectrum cannot pin down
the middle layers, while spectra at 0 and 60 degrees can. It then
simulates 24 runs of a hidden machine (the reference process with only
its thickness errors on: a 2 % rate bias and correlated run-to-run
noise), "measures" each with 0.2 % noise, and recovers each run's
thickness errors with `errors_from_spectra`. From the 24 recovered
error vectors it estimates the machine's bias per layer, with standard
errors, and fits a `GaussianTwin`.

```
T at 0 deg: predicted sigma of the thickness errors [0.0192 0.0366 0.028  0.0059 0.0014]
T at 0 deg, 60 deg s and p: predicted sigma of the thickness errors [0.0013 0.0025 0.0021 0.0013 0.0009]
recovered minus true, in reported standard deviations: rms 1.00 over 120 errors (1 expected), largest 2.70
smallest chi-square p-value of the 24 fits: 0.136
bias per layer:    [0.0169 0.0155 0.0177 0.0226 0.028 ]
  standard error:  [0.0035 0.0053 0.005  0.0063 0.0047]
pooled thickness bias 0.0201 +/- 0.0033 (hidden machine: 0.02)
twin scatter per layer:       [0.0174 0.0258 0.0243 0.0307 0.023 ]
hidden machine, same 24 runs: [0.0174 0.0248 0.0246 0.0304 0.023 ]
```

The recovered errors scatter around the hidden truth exactly as their
reported uncertainties say (rms 1.00 in units of the reported standard
deviation). The pooled bias, 0.0201 +/- 0.0033, matches the hidden
2 %, and the twin's run-to-run scatter matches the machine's. The
twin's scatter also contains the measurement noise, which here is
small.

**`examples/tutorial_monitored_run.py`: the errors of a whole
monitored run** (new in 0.11.0). The first tutorial judges each layer
on its own, as if the layers below it were exact. This one carries
the errors through the whole run with `monitoring_errors`, for the
same filter and noise, at every monitor wavelength from 0.40 to
0.80 um. It checks the result at the best wavelength against 2000 runs
simulated layer by layer with `simulate_monitored_runs`. It then picks
the wavelength that is best for the filter itself (the worst 10 % of
its merit) from the twin of each wavelength, and checks that choice
with simulated runs, the same noise at both wavelengths. Last, it
shows what a 0.2 % calibration offset of the monitor does. It runs in
about 10 seconds.

```
design merit 0.7704
usable wavelengths: 14 layer by layer, 11 for the whole run
best layer by layer: 0.470 um, worst relative error 0.0054 alone, 0.0123 in the whole run
best for the whole run: 0.490 um, worst relative error 0.0066 alone, 0.0101 in the whole run
at 0.490 um, sigma_t in nm:
layer  alone  whole run  simulated runs
    7  0.388      0.388   0.391 +/- 0.006
    6  0.450      0.676   0.655 +/- 0.010
    5  0.139      0.410   0.393 +/- 0.006
    4  0.138      0.239   0.237 +/- 0.004
    3  0.139      0.225   0.222 +/- 0.004
    2  0.181      0.294   0.293 +/- 0.005
    1  0.139      0.310   0.313 +/- 0.005
    0  0.086      0.174   0.174 +/- 0.003
correlation of layers 1 and 2: predicted -0.815, simulated -0.815
best for the filter (CVaR of the twin): 0.470 um
CVaR(10 %) at 0.470 um: simulated runs 0.770221 +/- 0.000003, twin 0.770208 +/- 0.000004
CVaR(10 %) at 0.490 um: simulated runs 0.770165 +/- 0.000005, twin 0.770152 +/- 0.000005
simulated runs, 0.470 um minus 0.490 um: 0.000056, 95 % interval 0.000048 to 0.000064
offset +0.2 %: thickness shifts (nm), layers in deposition order
  predicted: [-0.78  0.11  0.65 -0.28  0.26 -0.24  0.26 -0.14]
  simulated: [-0.83  0.13  0.67 -0.28  0.26 -0.24  0.26 -0.14]
```

In the whole run the worst error is more than twice as large as layer
by layer (0.0123 instead of 0.0054 at 0.470 um), and another
wavelength, 0.490 um, has the smallest worst-layer error. The
simulated runs agree with the prediction within 5 % for every layer
(layers 5 and 6 differ by more than their standard errors, by about
4 % and 3 %: the prediction is first order, and the simulation is
not). The correlation of layers 1 and 2 agrees to the third decimal. Yet for this filter the
best wavelength by the merit is still 0.470 um: the twin says so, and
the simulated runs confirm it with a paired interval that excludes
zero. The difference is tiny, because the merit of this design hardly
changes with errors below a nanometer. The twin's CVaR is about
1e-5 below that of the simulated runs at both wavelengths: the twin
is first order, and it also slightly overstates the scatter of layers
5 and 6. A calibration offset shifts every
layer in a fixed pattern, predicted to about 0.05 nm.
