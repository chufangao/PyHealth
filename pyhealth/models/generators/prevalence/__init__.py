"""Prevalence control for synthetic-EHR generators.

Interchangeable methods that make a fitted generator's per-code patient-level
prevalence match a target, behind one ``fit`` / ``generate`` / ``report``
interface (:class:`PrevalenceMethod`):

==============================  =============================================
:class:`ReferenceDecoding`      the generator as trained (no control)
:class:`LogitBiasCalibrator`    closed-loop per-code logit bias (proposed)
:class:`StaticLogRatioBias`     one-shot ``log(pi* / pi_hat)`` bias
:class:`CGMCalibrator`          closed loop with a squared-error update
:class:`ImportanceResampler`    importance resampling from a reference pool
:class:`RejectionSampler`       rejection sampling with the same weights
:class:`CodeThinning`           deletion of over-emitted codes
==============================  =============================================

Decoding settings (temperature, top-k, top-p, Bernoulli versus threshold
decoding) are not methods: pass them through ``generate_kwargs``.
"""

from .base import (
    EmissionSpace,
    PrevalenceMethod,
    code_prevalence,
    prevalence_jaccard,
    record_codes,
)
from .logit_bias import (
    CGMCalibrator,
    LogitBiasCalibrator,
    ReferenceDecoding,
    StaticLogRatioBias,
)
from .selection import (
    CodeThinning,
    ImportanceResampler,
    RejectionSampler,
    density_ratio_weights,
    incidence_matrix,
)

__all__ = [
    "CGMCalibrator",
    "CodeThinning",
    "EmissionSpace",
    "ImportanceResampler",
    "LogitBiasCalibrator",
    "PrevalenceMethod",
    "ReferenceDecoding",
    "RejectionSampler",
    "StaticLogRatioBias",
    "code_prevalence",
    "density_ratio_weights",
    "incidence_matrix",
    "prevalence_jaccard",
    "record_codes",
]
