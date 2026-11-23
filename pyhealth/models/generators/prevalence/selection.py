"""Post-hoc baselines: selection among generated records, and code thinning.

Author: Chufan Gao
Paper: Training-free prevalence calibration for synthetic-EHR generators.

These baselines leave the sampler alone and act on what it emitted:

- :class:`ImportanceResampler` and :class:`RejectionSampler` keep every
  record exactly as generated and only change *which* records are delivered,
  using one-shot density-ratio importance weights.
- :class:`CodeThinning` deletes over-emitted codes from generated records.

None of them can deliver a code the generator never emits, and none can
raise a code's prevalence above what the pool supports; :meth:`report`
states the target mass that is unreachable for that reason.
"""

import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from .base import (
    EmissionSpace,
    PrevalenceMethod,
    Record,
    prevalence_jaccard,
    record_codes,
)


def incidence_matrix(records: List[Record], code_list: List[str]) -> sp.csr_matrix:
    """Builds the sparse patient-by-code incidence matrix of a record list.

    Args:
        records: Patient records.
        code_list: Column order; codes outside the list are dropped.

    Returns:
        CSR matrix of shape ``(len(records), len(code_list))`` with a 1 where
        the patient carries the code.

    Examples:
        >>> X = incidence_matrix([{"visits": [["A"], ["A", "B"]]}], ["A", "B", "C"])
        >>> X.toarray().tolist()
        [[1.0, 1.0, 0.0]]
    """
    index = {c: i for i, c in enumerate(code_list)}
    rows, cols = [], []
    for i, record in enumerate(records):
        for code in record_codes(record):
            j = index.get(code)
            if j is not None:
                rows.append(i)
                cols.append(j)
    data = np.ones(len(rows), dtype=np.float64)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(records), len(code_list)))


def density_ratio_weights(
    incidence: sp.spmatrix, target: np.ndarray
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """One-shot importance weights under a product-of-marginals density ratio.

    Each pool patient ``i`` with code indicators ``x_ic`` is weighted by the
    ratio of the target to the generated distribution, both modelled as
    independent per-code Bernoullis::

        w_i  ~  prod_c (pi*_c / pi_hat_c)^x_ic * ((1-pi*_c) / (1-pi_hat_c))^(1-x_ic)

    over the codes the pool emits. There is no iteration and no cap: the
    weights are whatever the density ratio says. A patient carrying a code
    whose target is 0 gets weight 0.

    Args:
        incidence: Patient-by-code incidence matrix of the pool.
        target: Target prevalence, aligned with the matrix columns.

    Returns:
        ``(weights, info)``: weights normalised to sum to 1, and a dict with
        the effective sample size (``ess``, ``ess_frac``), the largest single
        weight share, the number of codes with a positive target that the
        pool never emits (``n_zero_support``) and their target mass
        (``unreachable_target_mass``).

    Raises:
        ValueError: If every pool patient has weight 0.
    """
    n_pool = incidence.shape[0]
    x = incidence.tocsc()
    pool_prev = np.asarray(x.sum(0)).ravel() / max(n_pool, 1)
    use = pool_prev > 0
    zero_support = (target > 0) & ~use
    ps, ph = target[use], pool_prev[use]
    kill = ps == 0.0
    with np.errstate(divide="ignore"):
        log_carry = np.log(np.where(kill, 1.0, ps)) - np.log(ph)
        log_absent = np.log1p(-ps) - np.log1p(-np.minimum(ph, 1.0 - 1e-12))
    log_absent = np.where(ph >= 1.0, 0.0, log_absent)
    x_use = x[:, np.flatnonzero(use)].tocsr()
    logw = float(log_absent.sum()) + np.asarray(
        x_use @ (log_carry - log_absent)
    ).ravel()
    if kill.any():
        carries_killed = np.asarray(
            x_use[:, np.flatnonzero(kill)].sum(1) > 0
        ).ravel()
        logw[carries_killed] = -np.inf
    finite = np.isfinite(logw)
    if not finite.any():
        raise ValueError("Every pool patient has zero importance weight.")
    logw = logw - logw[finite].max()
    w = np.exp(logw)
    w = w / w.sum()
    ess = 1.0 / float((w**2).sum())
    info = {
        "pool_size": int(n_pool),
        "ess": ess,
        "ess_frac": ess / n_pool,
        "max_weight_share": float(w.max()),
        "log_weight_spread": float(np.ptp(logw[finite])),
        "n_zero_weight": int((~finite).sum()),
        "n_zero_support": int(zero_support.sum()),
        "unreachable_target_mass": float(target[zero_support].sum()),
        "target_mass_total": float(target.sum()),
        "jaccard_pool": prevalence_jaccard(pool_prev, target),
        "jaccard_weighted": prevalence_jaccard(np.asarray(x.T @ w).ravel(), target),
    }
    return w, info


class _SelectionMethod(PrevalenceMethod):
    """Base of the methods that select among a fixed pool of generated records.

    Attributes:
        pool_: The reference-decoded pool drawn at fit time.
        weights_: Importance weight of each pool record (sums to 1).
    """

    def __init__(
        self,
        model,
        pool_size: int = 30000,
        seed: Optional[int] = None,
        space: Optional[EmissionSpace] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        device=None,
    ):
        super().__init__(model, space, generate_kwargs, device)
        if pool_size < 1:
            raise ValueError("pool_size must be at least 1")
        self.pool_size = int(pool_size)
        self.rng = np.random.default_rng(seed)
        self.pool_: List[Record] = []
        self.weights_: Optional[np.ndarray] = None

    def _fit(self) -> None:
        self.pool_ = self._draw(self.pool_size)
        x = incidence_matrix(self.pool_, self.space.code_list)
        self.weights_, info = density_ratio_weights(x, self.target_)
        self._info = info

    def _deliver(self, idx: np.ndarray) -> List[Record]:
        """Copies the selected pool records, renumbering patient ids."""
        counts = np.bincount(idx, minlength=len(self.pool_))
        n = max(len(idx), 1)
        self._info.update(
            {
                "n_delivered": int(len(idx)),
                "unique_delivered": int((counts > 0).sum()),
                "max_copies": int(counts.max()) if counts.size else 0,
                "duplicate_fraction": 1.0 - float((counts > 0).sum()) / n,
            }
        )
        out = []
        for k, i in enumerate(idx):
            record = copy.deepcopy(self.pool_[int(i)])
            record["patient_id"] = f"synthetic_{k}"
            out.append(record)
        return out


class ImportanceResampler(_SelectionMethod):
    """Baseline: sampling-importance-resampling from a reference pool.

    ``fit`` draws ``pool_size`` patients with reference decoding and weights
    them by :func:`density_ratio_weights`. ``generate`` draws records from
    the pool with replacement, proportionally to the weights. Records are
    delivered exactly as the generator made them, so within-record structure
    is untouched, but in a high-dimensional code space the weights
    concentrate on a few records and the delivered cohort is mostly
    duplicates; :meth:`report` gives the effective sample size and the
    duplicated fraction.

    Args:
        model: A fitted generator.
        pool_size: Number of patients in the reference pool.
        seed: Seed of the resampling draws.
        space: The generator's :class:`EmissionSpace`; inferred when omitted.
        generate_kwargs: Extra keyword arguments for ``generate``.
        device: Device passed to ``generate``.

    Examples:
        >>> method = ImportanceResampler(model, pool_size=30000, seed=0)
        >>> synthetic = method.fit(train_records).generate(6000)  # doctest: +SKIP
        >>> method.report()["ess"]  # doctest: +SKIP
    """

    def generate(self, num_samples: int) -> List[Record]:
        self._check_fitted()
        idx = self.rng.choice(
            len(self.pool_), size=int(num_samples), replace=True, p=self.weights_
        )
        return self._deliver(idx)


class RejectionSampler(_SelectionMethod):
    """Baseline: rejection sampling with the density-ratio weights.

    A pool record ``i`` is accepted with probability ``w_i / max_j w_j``. The
    sampler passes over the shuffled pool until ``num_samples`` records are
    accepted. An online rejection sampler would draw a fresh record for every
    trial; cycling a fixed pool reproduces its acceptance rate at a bounded
    generation cost, so :meth:`report` gives ``rejection_draws``, the number
    of generator draws the online sampler would have consumed, next to the
    ``draws_consumed`` actually spent on the pool.

    Args:
        model: A fitted generator.
        pool_size: Number of patients in the reference pool.
        max_passes: Passes over the pool after which sampling gives up.
        seed: Seed of the acceptance draws.
        space: The generator's :class:`EmissionSpace`; inferred when omitted.
        generate_kwargs: Extra keyword arguments for ``generate``.
        device: Device passed to ``generate``.

    Raises:
        RuntimeError: From ``generate``, if ``max_passes`` passes do not
            yield ``num_samples`` accepted records.

    Examples:
        >>> method = RejectionSampler(model, pool_size=30000, seed=0)
        >>> synthetic = method.fit(train_records).generate(6000)  # doctest: +SKIP
        >>> method.report()["acceptance_rate"]  # doctest: +SKIP
    """

    def __init__(
        self,
        model,
        pool_size: int = 30000,
        max_passes: int = 200000,
        seed: Optional[int] = None,
        space: Optional[EmissionSpace] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        device=None,
    ):
        super().__init__(model, pool_size, seed, space, generate_kwargs, device)
        self.max_passes = int(max_passes)

    def generate(self, num_samples: int) -> List[Record]:
        self._check_fitted()
        n_pool = len(self.pool_)
        accept = self.weights_ / self.weights_.max()
        idx: List[int] = []
        draws, passes = 0, 0
        while len(idx) < num_samples:
            if passes >= self.max_passes:
                raise RuntimeError(
                    f"RejectionSampler accepted {len(idx)} of {num_samples} records "
                    f"in {passes} passes; the acceptance rate is too low."
                )
            order = self.rng.permutation(n_pool)
            hit = np.flatnonzero(self.rng.random(n_pool) < accept[order])
            need = int(num_samples) - len(idx)
            if len(hit) >= need:
                # Charge the last pass only up to its final acceptance.
                draws += int(hit[need - 1]) + 1
                idx.extend(order[hit[:need]].tolist())
            else:
                draws += n_pool
                idx.extend(order[hit].tolist())
            passes += 1
        self._info.update(
            {
                "rejection_draws": int(draws),
                "rejection_passes": int(passes),
                "acceptance_rate": float(num_samples) / max(draws, 1),
            }
        )
        return self._deliver(np.asarray(idx, dtype=np.int64))


class CodeThinning(PrevalenceMethod):
    """Baseline: delete over-emitted codes from generated records.

    ``fit`` measures the generator's prevalence on ``n_cal`` reference-decoded
    patients and sets, per code, a keep probability
    ``min(1, pi*_c / pi_hat_c)``. ``generate`` draws fresh patients and, for
    each patient and each code it carries, removes the code from all of the
    patient's visits with one minus that probability. Visits left empty are
    dropped.

    Thinning is one-sided: it can lower an over-emitted code's prevalence but
    cannot raise an under-emitted one, and it deletes codes independently of
    the rest of the record. Codes whose target is below the measurement
    resolution ``1 / (2 * n_cal)`` share one keep probability, set from the
    band's total mass.

    Args:
        model: A fitted generator.
        n_cal: Patients drawn to measure the generator's prevalence.
        seed: Seed of the deletion draws.
        space: The generator's :class:`EmissionSpace`; inferred when omitted.
        generate_kwargs: Extra keyword arguments for ``generate``.
        device: Device passed to ``generate``.

    Attributes:
        keep_: Per-code keep probability, aligned to ``space.code_list``.

    Examples:
        >>> method = CodeThinning(model, n_cal=2000, seed=0)
        >>> synthetic = method.fit(train_records).generate(6000)  # doctest: +SKIP
        >>> method.report()["deleted_fraction"]  # doctest: +SKIP
    """

    def __init__(
        self,
        model,
        n_cal: int = 2000,
        seed: Optional[int] = None,
        space: Optional[EmissionSpace] = None,
        generate_kwargs: Optional[Dict[str, Any]] = None,
        device=None,
    ):
        super().__init__(model, space, generate_kwargs, device)
        if n_cal < 1:
            raise ValueError("n_cal must be at least 1")
        self.n_cal = int(n_cal)
        self.rng = np.random.default_rng(seed)
        self.keep_: Optional[np.ndarray] = None

    def _fit(self) -> None:
        ps = self.target_
        pi_hat = self._prevalence(self._draw(self.n_cal))
        floor = 0.5 / self.n_cal
        emitted = pi_hat > 0
        keep = np.ones(self.space.n_codes, dtype=np.float64)
        measurable = (ps >= floor) & emitted
        keep[measurable] = np.minimum(1.0, ps[measurable] / pi_hat[measurable])
        band = (ps > 0) & (ps < floor) & emitted
        if band.any():
            keep[band] = min(1.0, float(ps[band].sum()) / float(pi_hat[band].sum()))
        keep[ps <= 0] = 0.0
        zero_support = (ps > 0) & ~emitted
        self.keep_ = keep
        self._info = {
            "n_codes_thinned": int((keep < 1.0).sum()),
            "n_zero_support": int(zero_support.sum()),
            "unreachable_target_mass": float(ps[zero_support].sum()),
            "target_mass_total": float(ps.sum()),
        }

    def generate(self, num_samples: int) -> List[Record]:
        self._check_fitted()
        index = {c: i for i, c in enumerate(self.space.code_list)}
        n_codes, n_deleted = 0, 0
        out = []
        for record in self._draw(num_samples):
            drop = set()
            for code in sorted(record_codes(record), key=str):
                j = index.get(code)
                if j is not None and self.rng.random() > self.keep_[j]:
                    drop.add(code)
            record = dict(record)
            visits = record.get("visits", [])
            nested = any(isinstance(v, (list, tuple)) for v in visits)
            if nested:
                kept_visits = []
                for visit in visits:
                    kept = [c for c in visit if c not in drop]
                    n_codes += len(visit)
                    n_deleted += len(visit) - len(kept)
                    if kept:
                        kept_visits.append(kept)
                record["visits"] = kept_visits
            else:
                kept = [c for c in visits if c not in drop]
                n_codes += len(visits)
                n_deleted += len(visits) - len(kept)
                record["visits"] = kept
            out.append(record)
        self._info.update(
            {
                "n_delivered": int(num_samples),
                "n_code_instances": int(n_codes),
                "n_deleted": int(n_deleted),
                "deleted_fraction": n_deleted / max(n_codes, 1),
            }
        )
        return out
