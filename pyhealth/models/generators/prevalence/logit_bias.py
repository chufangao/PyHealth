"""Bias-based prevalence control: the calibrated logit bias and its baselines.

Author: Chufan Gao
Paper: Training-free prevalence calibration for synthetic-EHR generators.

All methods here act through one actuator: a per-code additive bias on the
generator's emission logits (the ``logit_bias`` argument of ``generate``). The
generator's weights are never touched. They differ only in how the bias is
chosen:

- :class:`ReferenceDecoding`: no bias; the generator as trained.
- :class:`StaticLogRatioBias`: one measurement, ``b = log(pi* / pi_hat)``.
- :class:`LogitBiasCalibrator`: the proposed closed loop. Each round measures
  the prevalence realised *under the current bias* and takes a Robbins-Monro
  step on the log-prevalence residual, so the fixed point is
  ``pi_hat = pi*`` whatever the sampler does downstream of the logits
  (top-k/top-p truncation, Bernoulli decoding, visit structure).
- :class:`CGMCalibrator`: the same loop with the squared-error gradient update
  of calibrated generative modelling instead of the log-residual step.
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .base import EmissionSpace, PrevalenceMethod, Record, prevalence_jaccard


class ReferenceDecoding(PrevalenceMethod):
    """The uncontrolled generator: reference decoding, no bias.

    The baseline every other method is compared against. ``fit`` only records
    the target so that :meth:`report` can be read alongside the others.

    Args:
        model: A fitted generator.
        space: Its :class:`EmissionSpace`; inferred when omitted.
        generate_kwargs: Extra keyword arguments for ``generate``.
        device: Device passed to ``generate``.

    Examples:
        >>> method = ReferenceDecoding(model).fit(train_records)
        >>> synthetic = method.generate(1000)
    """

    def _fit(self) -> None:
        pass

    def generate(self, num_samples: int) -> List[Record]:
        self._check_fitted()
        return self._draw(num_samples)


class _BiasMethod(PrevalenceMethod):
    """Base of the methods that deliver samples under a fitted per-code bias.

    Attributes:
        bias_: Fitted per-code bias (numpy, aligned to ``space.code_list``).
        trace_: Per-round diagnostics of the fit.
    """

    def __init__(
        self,
        model,
        n_cal: int = 2000,
        clamp: float = 4.0,
        seed: Optional[int] = None,
        space: Optional[EmissionSpace] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        device=None,
    ):
        super().__init__(model, space, generate_kwargs, device)
        if n_cal < 1:
            raise ValueError("n_cal must be at least 1")
        self.n_cal = int(n_cal)
        self.clamp = float(clamp)
        self.seed = seed
        self.bias_: Optional[np.ndarray] = None
        self.trace_: List[Dict[str, Any]] = []

    def _measure(self, bias: Optional[np.ndarray], round_idx: int) -> np.ndarray:
        """Realised prevalence of a fresh ``n_cal`` batch under ``bias``."""
        if self.seed is not None:
            # Decorrelate the rounds' measurement noise, reproducibly.
            torch.manual_seed(int(self.seed) * 1000 + round_idx)
            np.random.seed(int(self.seed) * 1000 + round_idx)
        return self._prevalence(self._draw(self.n_cal, bias))

    def _trace(self, round_idx: int, pi_hat: np.ndarray, bias: np.ndarray, **extra):
        err = np.abs(pi_hat - self.target_)
        self.trace_.append(
            {
                "round": int(round_idx),
                "l1": float(err.sum()),
                "mean_abs_error": float(err.mean()) if err.size else 0.0,
                "jaccard": prevalence_jaccard(pi_hat, self.target_),
                "bias_abs_mean": float(np.abs(bias).mean()) if bias.size else 0.0,
                **extra,
            }
        )

    def generate(self, num_samples: int) -> List[Record]:
        self._check_fitted()
        return self._draw(num_samples, self.bias_)

    def report(self) -> Dict[str, Any]:
        out = super().report()
        out["trace"] = list(self.trace_)
        if self.bias_ is not None:
            out["bias_abs_mean"] = float(np.abs(self.bias_).mean())
            out["n_bias_at_clamp"] = int((np.abs(self.bias_) >= self.clamp).sum())
        return out


class StaticLogRatioBias(_BiasMethod):
    """One-shot bias ``b = clip(log(pi* / pi_hat), -C, C)``.

    Measures the generator's prevalence once, under reference decoding, and
    sets the bias to the log ratio. It is exact only if a logit shift of ``b``
    moved a code's prevalence by a factor ``exp(b)``, which truncation,
    saturation and multi-visit records all break; the closed loop of
    :class:`LogitBiasCalibrator` exists to remove that assumption.

    Codes with target 0 are pinned to ``-clamp``; codes the measurement never
    saw but the target has are pushed to ``+clamp``.

    Args:
        model: A fitted generator whose ``generate`` accepts ``logit_bias``.
        n_cal: Patients drawn for the single measurement.
        clamp: Bound ``C`` on the absolute bias.
        seed: Optional seed for the measurement batch.
        space: The generator's :class:`EmissionSpace`; inferred when omitted.
        generate_kwargs: Extra keyword arguments for ``generate``.
        device: Device passed to ``generate``.

    Examples:
        >>> method = StaticLogRatioBias(model, n_cal=2000).fit(train_records)
        >>> synthetic = method.generate(1000)
    """

    def _fit(self) -> None:
        self.trace_ = []
        ps = self.target_
        pi_hat = self._measure(None, 0)
        bias = np.log(np.clip(ps, 1e-12, None)) - np.log(np.clip(pi_hat, 1e-12, None))
        bias = np.clip(bias, -self.clamp, self.clamp)
        bias[ps <= 0] = -self.clamp
        self._trace(0, pi_hat, np.zeros_like(bias))
        self.bias_ = bias.astype(np.float32)


class LogitBiasCalibrator(_BiasMethod):
    """Closed-loop calibration of a per-code logit bias (the proposed method).

    For ``n_rounds`` rounds, draw ``n_cal`` patients under the current bias
    ``b_k``, measure the realised patient-level prevalence ``pi_hat_k`` and
    update every code ``c``::

        b_{k+1}[c] = clip(b_k[c] + eta_k * (log pi*[c] - log pi_hat_k[c]), -C, C)

    The loop is training-free and two-sided: over-emitted codes are pushed
    down and under-emitted codes up, including codes that reference decoding
    never emits (which no selection method can recover).

    A batch of ``n_cal`` patients cannot resolve a single code whose target
    sits below ``1 / (2 * n_cal)``. ``subfloor`` sets what happens to those
    codes:

    - ``"pooled"`` (default): they are controlled as one band. The band's
      total emitted mass is measurable even when its members are not, so each
      member receives the band's common log ratio.
    - ``"freeze"``: a sub-floor code with a zero measurement keeps its
      current bias. Adequate for independent sigmoid decoders; under a
      softmax decoder the boosted codes still take mass from the frozen ones.
    - ``"off"``: every code is treated alike with the measurement floored at
      ``1 / (2 * n_cal)``, which drives unresolvable rare codes to ``-C``.

    Args:
        model: A fitted generator whose ``generate`` accepts ``logit_bias``.
        n_cal: Patients drawn per calibration round.
        n_rounds: Number of calibration rounds.
        eta: Step size.
        clamp: Bound ``C`` on the absolute bias.
        step_schedule: ``"fixed"`` (``eta``), ``"sqrt"`` (``eta / sqrt(k+1)``)
            or ``"harmonic"`` (``eta / (k+1)``).
        subfloor: ``"pooled"``, ``"freeze"`` or ``"off"`` (see above).
        exclude_codes: Codes left out of the update (their bias stays 0).
            Under a softmax decoder this is not neutral: biasing the other
            codes still shifts an excluded code's share.
        seed: Optional seed; round ``k`` is seeded with ``1000 * seed + k``.
        space: The generator's :class:`EmissionSpace`; inferred when omitted.
        generate_kwargs: Extra keyword arguments for ``generate``. The same
            arguments are used for calibration and for delivery, since the
            fixed point holds only for the sampler that was measured.
        device: Device passed to ``generate``.

    Examples:
        >>> from pyhealth.models.generators.prevalence import LogitBiasCalibrator
        >>> method = LogitBiasCalibrator(model, n_cal=2000, n_rounds=5)
        >>> method.fit(train_records)  # doctest: +SKIP
        >>> synthetic = method.generate(6000)  # doctest: +SKIP
        >>> method.report()["trace"][-1]["jaccard"]  # doctest: +SKIP
    """

    def __init__(
        self,
        model,
        n_cal: int = 2000,
        n_rounds: int = 5,
        eta: float = 0.7,
        clamp: float = 4.0,
        step_schedule: str = "fixed",
        subfloor: str = "pooled",
        exclude_codes: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        space: Optional[EmissionSpace] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        device=None,
    ):
        super().__init__(model, n_cal, clamp, seed, space, generate_kwargs, device)
        if step_schedule not in ("fixed", "sqrt", "harmonic"):
            raise ValueError(f"Unknown step_schedule: {step_schedule!r}")
        if subfloor not in ("pooled", "freeze", "off"):
            raise ValueError(f"Unknown subfloor: {subfloor!r}")
        self.n_rounds = int(n_rounds)
        self.eta = float(eta)
        self.step_schedule = step_schedule
        self.subfloor = subfloor
        self.exclude_codes = set(exclude_codes or ())

    def _eta(self, round_idx: int) -> float:
        if self.step_schedule == "harmonic":
            return self.eta / (round_idx + 1)
        if self.step_schedule == "sqrt":
            return self.eta / ((round_idx + 1) ** 0.5)
        return self.eta

    def _fit(self) -> None:
        self.trace_ = []
        ps = self.target_
        floor = 0.5 / self.n_cal
        active = np.array(
            [c not in self.exclude_codes for c in self.space.code_list], dtype=bool
        )
        zero_target = ps <= 0
        # Codes one batch cannot resolve individually: controlled as a band.
        band = (ps < floor) & (ps > 0) & active
        band_target = float(ps[band].sum())
        ratio_floor = floor / max(band_target, 1e-12)
        log_target = np.log(np.clip(ps, 1e-12, None))

        bias = np.zeros(self.space.n_codes, dtype=np.float64)
        bias[zero_target] = -self.clamp
        for k in range(self.n_rounds):
            measured = self._measure(bias, k)
            pi_hat = measured.copy()
            extra: Dict[str, Any] = {"eta": self._eta(k)}
            if self.subfloor == "off":
                pi_hat = np.maximum(pi_hat, floor)
            else:
                pi_hat[~band] = np.maximum(pi_hat[~band], floor)
                if self.subfloor == "freeze":
                    frozen = band & (pi_hat < floor)
                    pi_hat[frozen] = ps[frozen]
                    extra["n_frozen"] = int(frozen.sum())
                elif band_target > 0:
                    # One common ratio for the whole band: a member seen once
                    # is pure counting noise, the band's total mass is not.
                    ratio = max(float(pi_hat[band].sum()) / band_target, ratio_floor)
                    pi_hat[band] = ps[band] * ratio
                    extra["band_size"] = int(band.sum())
                    extra["band_mass_ratio"] = float(ratio)
            self._trace(k, measured, bias, **extra)
            residual = log_target - np.log(np.clip(pi_hat, 1e-12, None))
            bias = bias + np.where(active, self._eta(k) * residual, 0.0)
            bias = np.clip(bias, -self.clamp, self.clamp)
            bias[zero_target] = -self.clamp
        self.bias_ = bias.astype(np.float32)


class CGMCalibrator(_BiasMethod):
    """Baseline: the calibrated-generative-modelling update on the same bias.

    Runs the same measure-and-update loop as :class:`LogitBiasCalibrator` on
    the same actuator, but with a gradient step on the squared prevalence
    error and an optional ridge anchor, the objective of calibrated generative
    models (Smith et al., 2025, arXiv:2510.10020)::

        g_k[c]     = 2 * pi_hat[c] * (1 - pi_hat[c]) * (pi_hat[c] - pi*[c])
        b_{k+1}[c] = clip(b_k[c] - eta * (g_k[c] + lam * b_k[c]), -C, C)

    Only the update rule differs, which isolates what the log-residual step
    contributes. The gradient factor ``pi_hat * (1 - pi_hat)`` vanishes for
    rare codes, so this update moves the tail slowly.

    Args:
        model: A fitted generator whose ``generate`` accepts ``logit_bias``.
        n_cal: Patients drawn per calibration round.
        n_rounds: Number of calibration rounds.
        eta: Step size.
        lam: Ridge coefficient anchoring the bias at 0.
        clamp: Bound ``C`` on the absolute bias.
        exclude_codes: Codes left out of the update.
        seed: Optional seed; round ``k`` is seeded with ``1000 * seed + k``.
        space: The generator's :class:`EmissionSpace`; inferred when omitted.
        generate_kwargs: Extra keyword arguments for ``generate``.
        device: Device passed to ``generate``.

    Examples:
        >>> method = CGMCalibrator(model, n_cal=2000, n_rounds=12)
        >>> synthetic = method.fit(train_records).generate(6000)  # doctest: +SKIP
    """

    def __init__(
        self,
        model,
        n_cal: int = 2000,
        n_rounds: int = 12,
        eta: float = 5.0,
        lam: float = 0.0,
        clamp: float = 4.0,
        exclude_codes: Optional[Sequence[str]] = None,
        seed: Optional[int] = None,
        space: Optional[EmissionSpace] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        device=None,
    ):
        super().__init__(model, n_cal, clamp, seed, space, generate_kwargs, device)
        self.n_rounds = int(n_rounds)
        self.eta = float(eta)
        self.lam = float(lam)
        self.exclude_codes = set(exclude_codes or ())

    def _fit(self) -> None:
        self.trace_ = []
        ps = self.target_
        active = np.array(
            [c not in self.exclude_codes for c in self.space.code_list], dtype=bool
        )
        zero_target = ps <= 0
        bias = np.zeros(self.space.n_codes, dtype=np.float64)
        bias[zero_target] = -self.clamp
        for k in range(self.n_rounds):
            pi_hat = self._measure(bias, k)
            self._trace(k, pi_hat, bias, eta=self.eta, lam=self.lam)
            slope = np.clip(pi_hat * (1.0 - pi_hat), 1e-8, None)
            grad = 2.0 * slope * (pi_hat - ps) + self.lam * bias
            bias = bias - np.where(active, self.eta * grad, 0.0)
            bias = np.clip(bias, -self.clamp, self.clamp)
            bias[zero_target] = -self.clamp
        self.bias_ = bias.astype(np.float32)
