"""Shared pieces of the prevalence-control methods.

Author: Chufan Gao
Paper: Training-free prevalence calibration for synthetic-EHR generators.

A *prevalence-control method* takes a fitted synthetic-EHR generator and a
target per-code patient-level prevalence (normally the training data's) and
delivers synthetic patients whose code prevalence is closer to that target.
Every method in :mod:`pyhealth.models.generators.prevalence` shares one
interface (:class:`PrevalenceMethod`), so the proposed calibration and its
baselines can be swapped on any generator:

.. code-block:: python

    method = LogitBiasCalibrator(model, n_cal=2000)
    method.fit(train_records)            # or a {code: prevalence} dict
    synthetic = method.generate(6000)    # same record shape as model.generate
    method.report()                      # draws consumed, diagnostics

*Patient-level prevalence* of a code is the fraction of patients who carry it
at least once, in any visit.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np
import torch

SPECIAL_CODES = (None, "<pad>", "<unk>")

Record = Dict[str, Any]
Target = Union[Mapping[str, float], Sequence[Record]]


def record_codes(record: Record) -> set:
    """Returns the set of codes one patient record carries.

    Accepts both record shapes the generators emit: nested
    ``{"visits": [[code, ...], ...]}`` (HALO, GPT2, PromptEHR) and flat
    ``{"visits": [code, ...]}`` (MedGAN, CorGAN).

    Args:
        record: A generated or real patient record with a ``"visits"`` field.

    Returns:
        The set of distinct codes over all of the patient's visits.

    Examples:
        >>> sorted(record_codes({"visits": [["A", "B"], ["B", "C"]]}))
        ['A', 'B', 'C']
        >>> sorted(record_codes({"visits": ["A", "B"]}))
        ['A', 'B']
    """
    bag = set()
    for visit in record.get("visits", []):
        if isinstance(visit, (list, tuple, set)):
            bag.update(visit)
        else:
            bag.add(visit)
    return bag


def code_prevalence(records: Iterable[Record], code_list: Sequence[str]) -> np.ndarray:
    """Computes patient-level code prevalence over an ordered code list.

    Args:
        records: Patient records (see :func:`record_codes` for the shapes).
        code_list: The codes to score, in output order. Codes outside the
            list are ignored.

    Returns:
        Float64 array of length ``len(code_list)``; entry ``i`` is the
        fraction of patients carrying ``code_list[i]``. All zeros when
        ``records`` is empty.

    Examples:
        >>> recs = [{"visits": [["A"]]}, {"visits": [["A", "B"]]}]
        >>> code_prevalence(recs, ["A", "B", "C"]).tolist()
        [1.0, 0.5, 0.0]
    """
    index = {c: i for i, c in enumerate(code_list)}
    counts = np.zeros(len(code_list), dtype=np.float64)
    n = 0
    for record in records:
        for code in record_codes(record):
            j = index.get(code)
            if j is not None:
                counts[j] += 1.0
        n += 1
    return counts / n if n else counts


def prevalence_jaccard(pi_a: np.ndarray, pi_b: np.ndarray) -> float:
    """Weighted Jaccard similarity of two prevalence vectors.

    ``sum_c min(a_c, b_c) / sum_c max(a_c, b_c)``: 1 when the vectors agree
    code by code, 0 when their supports are disjoint. Unlike a correlation it
    stays defined on rare-code strata where one vector is almost all zero.

    Args:
        pi_a: First prevalence vector.
        pi_b: Second prevalence vector, aligned with ``pi_a``.

    Returns:
        The weighted Jaccard similarity in ``[0, 1]`` (0.0 if both are zero).

    Examples:
        >>> prevalence_jaccard(np.array([0.2, 0.1]), np.array([0.1, 0.1]))
        0.6666666666666666
    """
    a = np.asarray(pi_a, dtype=np.float64)
    b = np.asarray(pi_b, dtype=np.float64)
    den = float(np.maximum(a, b).sum())
    return float(np.minimum(a, b).sum() / den) if den > 0 else 0.0


class EmissionSpace:
    """Where a generator emits codes, and how to bias them.

    A generator scores a fixed vector of *emission slots* at every sampling
    step (HALO: one sigmoid logit per vocabulary entry; GPT2/PromptEHR: the
    next-token logits; MedGAN/CorGAN: the decoder's multi-hot output). This
    class records which slot belongs to which code, so that a per-code bias
    can be assembled into the full-length ``logit_bias`` the generator's
    ``generate`` accepts.

    Args:
        code_list: Decodable codes, in the order the per-code bias uses.
        slots: ``slots[i]`` is the emission slot of ``code_list[i]``.
        dim: Total number of emission slots (special tokens included).
        generate_kwargs: Keyword arguments every ``generate`` call should
            carry so that calibration measures the same sampler it later
            draws from (e.g. ``{"random_sampling": True}`` for the GANs).

    Examples:
        >>> space = EmissionSpace(["A", "B"], [2, 3], dim=6)
        >>> space.assemble([0.5, -1.0]).tolist()
        [0.0, 0.0, 0.5, -1.0, 0.0, 0.0]
    """

    def __init__(
        self,
        code_list: Sequence[str],
        slots: Sequence[int],
        dim: int,
        generate_kwargs: Optional[Dict[str, Any]] = None,
    ):
        if len(code_list) != len(slots):
            raise ValueError("code_list and slots must have the same length")
        self.code_list = list(code_list)
        self.slots = torch.as_tensor(list(slots), dtype=torch.long)
        self.dim = int(dim)
        self.generate_kwargs = dict(generate_kwargs or {})

    @property
    def n_codes(self) -> int:
        """Number of decodable codes."""
        return len(self.code_list)

    def assemble(self, code_bias) -> torch.Tensor:
        """Expands a per-code bias into a full emission-space bias.

        Args:
            code_bias: Length-``n_codes`` array-like, aligned to ``code_list``.

        Returns:
            Float32 tensor of length ``dim``; zero on slots that carry no
            decodable code (special tokens, padding).
        """
        code_bias = torch.as_tensor(code_bias, dtype=torch.float32).reshape(-1).cpu()
        if code_bias.shape[0] != self.n_codes:
            raise ValueError(
                f"code_bias has length {code_bias.shape[0]}, expected {self.n_codes}"
            )
        full = torch.zeros(self.dim, dtype=torch.float32)
        full[self.slots] = code_bias
        return full

    @classmethod
    def from_model(cls, model) -> "EmissionSpace":
        """Builds the emission space of a built-in PyHealth generator.

        Supports :class:`~pyhealth.models.HALO`, :class:`~pyhealth.models.GPT2`,
        :class:`~pyhealth.models.PromptEHR`, :class:`~pyhealth.models.MedGAN`
        and :class:`~pyhealth.models.CorGAN`. For any other generator whose
        ``generate`` accepts ``logit_bias``, construct an
        :class:`EmissionSpace` directly and pass it as ``space=``.

        Args:
            model: A fitted generator instance.

        Returns:
            The generator's :class:`EmissionSpace`.

        Raises:
            TypeError: If the generator family is not recognised.
        """
        if hasattr(model, "_idx_to_code") and hasattr(model, "input_dim"):
            # MedGAN / CorGAN: multi-hot decoder output, Bernoulli decoding
            # (thresholding has no per-code randomness for a bias to steer).
            items = [
                (code, idx)
                for idx, code in enumerate(model._idx_to_code)
                if code not in SPECIAL_CODES
            ]
            dim, kwargs = model.input_dim, {"random_sampling": True}
        elif hasattr(model, "visits_processor") and hasattr(
            model.visits_processor, "code_vocab"
        ):
            items = [
                (code, idx)
                for code, idx in model.visits_processor.code_vocab.items()
                if code not in SPECIAL_CODES
            ]
            if hasattr(model, "halo_model"):
                dim, kwargs = model.config.total_vocab_size, {"random_sampling": True}
            elif hasattr(model, "mask_id"):  # PromptEHR: 5 special tokens
                dim, kwargs = model.code_vocab_size + 5, {}
            elif hasattr(model, "delim_id"):  # GPT2: 3 special tokens
                dim, kwargs = model.code_vocab_size + 3, {}
            else:
                raise TypeError(
                    f"Cannot infer the emission space of {type(model).__name__}; "
                    "pass space=EmissionSpace(...) explicitly."
                )
        else:
            raise TypeError(
                f"Cannot infer the emission space of {type(model).__name__}; "
                "pass space=EmissionSpace(...) explicitly."
            )
        return cls([c for c, _ in items], [i for _, i in items], dim, kwargs)


class PrevalenceMethod(ABC):
    """Common interface of every prevalence-control method.

    Subclasses implement :meth:`_fit` and :meth:`generate`. :meth:`fit`
    resolves the target into a prevalence vector aligned to
    ``self.space.code_list`` first.

    Args:
        model: A fitted generator whose ``generate(num_samples, device=...)``
            returns patient records. Bias-based methods additionally need
            ``generate`` to accept ``logit_bias``.
        space: The generator's :class:`EmissionSpace`. Inferred with
            :meth:`EmissionSpace.from_model` when omitted.
        generate_kwargs: Extra keyword arguments for every ``generate`` call;
            they override the emission space's defaults.
        device: Device passed to ``generate``.

    Attributes:
        target_: Target prevalence aligned to ``space.code_list`` (after fit).
        draws_: Number of patients drawn from the generator so far, counting
            calibration batches, pools and delivered samples.
    """

    def __init__(
        self,
        model,
        space: Optional[EmissionSpace] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        device=None,
    ):
        self.model = model
        self.space = space if space is not None else EmissionSpace.from_model(model)
        self.generate_kwargs = {**self.space.generate_kwargs, **(generate_kwargs or {})}
        self.device = device
        self.target_: Optional[np.ndarray] = None
        self.draws_ = 0
        self._info: Dict[str, Any] = {}

    # -- shared helpers ----------------------------------------------------
    def _draw(self, num_samples: int, code_bias=None) -> List[Record]:
        """Draws patients from the generator, optionally under a per-code bias."""
        kwargs = dict(self.generate_kwargs)
        if code_bias is not None:
            kwargs["logit_bias"] = self.space.assemble(code_bias)
        self.draws_ += int(num_samples)
        return self.model.generate(int(num_samples), device=self.device, **kwargs)

    def _prevalence(self, records: Iterable[Record]) -> np.ndarray:
        return code_prevalence(records, self.space.code_list)

    def _resolve_target(self, target: Target) -> np.ndarray:
        if isinstance(target, Mapping):
            return np.array(
                [float(target.get(c, 0.0)) for c in self.space.code_list],
                dtype=np.float64,
            )
        return self._prevalence(target)

    def _check_fitted(self) -> None:
        if self.target_ is None:
            raise RuntimeError(f"Call {type(self).__name__}.fit(target) first.")

    # -- interface ---------------------------------------------------------
    def fit(self, target: Target) -> "PrevalenceMethod":
        """Fits the method to a target prevalence.

        Args:
            target: Either a ``{code: prevalence}`` mapping (codes missing
                from it have target 0) or a list of real patient records, in
                which case their patient-level prevalence is the target.

        Returns:
            ``self``, so calls can be chained.
        """
        self.target_ = self._resolve_target(target)
        self._fit()
        return self

    @abstractmethod
    def _fit(self) -> None:
        """Method-specific fitting against ``self.target_``."""

    @abstractmethod
    def generate(self, num_samples: int) -> List[Record]:
        """Delivers ``num_samples`` synthetic patients under the method.

        Args:
            num_samples: Number of patients to deliver.

        Returns:
            List of patient records in the generator's own output shape.
        """

    def report(self) -> Dict[str, Any]:
        """Returns the method's diagnostics.

        Returns:
            A dict with at least ``"method"`` and ``"draws_consumed"`` (total
            generator draws so far), plus method-specific entries such as the
            calibration trace, effective sample size or duplicated fraction.
        """
        return {
            "method": type(self).__name__,
            "draws_consumed": int(self.draws_),
            **self._info,
        }
