"""fabtwin: learned generative process twins for yield-aware inverse
design of multilayer optics.

Generalized library form of the FabGAN-ID framework (T. M. Mahim,
M. N. Islam, M. M. Rahman, A. S. M. Mohsin, "FabGAN-ID: Learning the
Fabrication Process for Yield-Aware Inverse Design of Multilayer
Photonic Sensor Filters", IEEE Sensors Journal, 2026): exact
transfer-matrix physics with a hand-derived discrete adjoint (no
autodiff framework required), a parametric six-mechanism virtual
deposition process, Gaussian and learned (conditional WGAN-GP, the
optional [twin] JAX extra) process twins on a common error
parameterization, probe-seeded adjoint inverse design, and pathwise
CVaR robustification through twin and physics at once. The guiding
principle of the paper is the guiding principle of the package:
learn what cannot be simulated; differentiate what can.
"""
from .materials import (SI3N4_LUKE2015, SIO2_MALITSON1965,
                        SellmeierMaterial, TabulatedMaterial,
                        dispersion_shape, layer_index, sellmeier)
from .tmm import (bandpass_weights, merit, notch_weights, reflectance,
                  stack_rt, transmittance, weights_from_reflectance)
from .adjoint import merit_and_grad, transmittance_and_grads
from .process import PAPER_PROCESS, DepositionProcess
from .twins import GaussianTwin, apply_errors, errors_from_traces
from .risk import (cvar, cvar_difference, cvar_interval,
                   evaluate_under_process, pass_fail, tail_statistics,
                   yield_fraction, yield_interval)
from .design import DesignBox, adam_ascent, inverse_design, random_search
from .robust import (TwinEnsemble, cvar_objective_and_grad,
                     robustify, ru_objective_and_grad)
from .data import (load_spectrum_csv, load_traces_csv, save_traces_csv,
                   validate_traces)
from .reverse import (JointRecovery, Measurement, RecoveryPlan,
                      SpectrumRecovery, errors_from_spectra,
                      errors_from_spectrum, recovery_precision)
from .lab import design_recipes, maximin_distance, runs_for_twin_mean
from .conformal import (AdaptiveConformal, conformal_coverage_exact,
                        conformal_interval, conformal_quantile,
                        mondrian_quantiles)
from .fidelity import (distribution_distances, drift_test,
                       energy_distance, induced_merits, moment_errors,
                       novelty_pvalues, twin_fidelity_report)
from .gradients import layer_indices, stack_rta_and_grads
from .merits import (FunctionMerit, LinearMerit, OpticalModel,
                     SpecMarginMerit, TargetMerit, model_merit_and_grad,
                     model_spectra)
from .correct import reoptimize_remaining
from .monitor import (MonitoringErrors, MonitoringPlan, monitoring_errors,
                      monitoring_plan, simulate_monitored_runs)
from .needle import NeedleResult, needle_design, needle_function

__version__ = "0.14.0"
__all__ = [
    "SellmeierMaterial", "TabulatedMaterial", "SI3N4_LUKE2015",
    "SIO2_MALITSON1965",
    "sellmeier", "dispersion_shape", "layer_index",
    "transmittance", "reflectance", "stack_rt", "merit",
    "notch_weights", "bandpass_weights", "weights_from_reflectance",
    "transmittance_and_grads", "merit_and_grad",
    "DepositionProcess", "PAPER_PROCESS",
    "GaussianTwin", "errors_from_traces", "apply_errors",
    "cvar", "tail_statistics", "pass_fail", "yield_fraction",
    "evaluate_under_process",
    "DesignBox", "inverse_design", "random_search", "adam_ascent",
    "cvar_objective_and_grad", "robustify",
    "load_traces_csv", "save_traces_csv", "validate_traces",
    "SpectrumRecovery", "errors_from_spectrum",
    "moment_errors", "distribution_distances", "induced_merits",
    "twin_fidelity_report",
    "design_recipes", "runs_for_twin_mean",
    "conformal_quantile", "conformal_interval",
    "conformal_coverage_exact",
    # new in 0.7.0
    "stack_rta_and_grads", "layer_indices",
    "LinearMerit", "TargetMerit", "SpecMarginMerit", "FunctionMerit",
    "OpticalModel", "model_spectra", "model_merit_and_grad",
    "ru_objective_and_grad", "TwinEnsemble",
    "Measurement", "JointRecovery", "errors_from_spectra",
    "energy_distance", "drift_test", "novelty_pvalues",
    "mondrian_quantiles", "AdaptiveConformal",
    "maximin_distance", "reoptimize_remaining",
    # new in 0.8.0
    "yield_interval", "cvar_interval", "cvar_difference",
    # new in 0.9.0
    "load_spectrum_csv", "recovery_precision", "RecoveryPlan",
    # new in 0.10.0
    "monitoring_plan", "MonitoringPlan",
    # new in 0.11.0
    "monitoring_errors", "MonitoringErrors", "simulate_monitored_runs",
    # new in 0.14.0
    "needle_design", "needle_function", "NeedleResult",
]
