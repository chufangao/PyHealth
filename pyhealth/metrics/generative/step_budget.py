"""Decoding-step budgets for synthetic-EHR generators.

Author: Chufan Gao
Paper: How Many Decoding Steps Do Diagnosis Codes Need?

A generator that commits several codes of a visit in one sampling step cannot
make those codes depend on each other, so the fewer steps it spends per visit,
the more of the within-visit co-occurrence structure it loses. This module
measures that loss and reads off the smallest step count that avoids it:

    - :func:`visit_cooccurrence_score` scores how well a synthetic cohort
      reproduces which codes occur together in a visit, with the per-code
      rates controlled for.
    - :func:`read_step_budget` takes that score at a grid of step counts,
      fits a saturating curve to it, and returns the step count at which a
      target share of the gap between one step and full sequential decoding
      is recovered.

Typical use, with a generator whose step count is a decode-time setting
(:class:`~pyhealth.models.AnyOrderEHR`):

.. code-block:: python

    grid = [1, 2, 4, 8, None]                      # None = one code per step
    scores = []
    for steps in grid:
        syn_df = to_evaluation_dataframe(model.generate(n, steps=steps))
        scores.append(visit_cooccurrence_score(train_df, syn_df))
    budget = read_step_budget([1, 2, 4, 8, max_codes], scores, target=0.95)

The budget is relative to the model's own one-step and full-sequence scores and
specific to this score and target; it says how many steps this checkpoint needs
to reach its own ceiling, not how good that ceiling is.
"""

import logging
import warnings
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["visit_cooccurrence_score", "read_step_budget"]


def _visit_matrix(
    ehr: pd.DataFrame,
    codes: Sequence[str],
    subject_col: str,
    visit_col: str,
    code_col: str,
) -> np.ndarray:
    """Dense visit-by-code 0/1 matrix over ``codes`` (one row per visit)."""
    visits = ehr[[subject_col, visit_col]].drop_duplicates()
    keys = pd.MultiIndex.from_frame(visits)
    index = {c: j for j, c in enumerate(codes)}
    matrix = np.zeros((len(keys), len(codes)), dtype=np.float64)
    sub = ehr[[subject_col, visit_col, code_col]].drop_duplicates()
    cols = sub[code_col].astype(str).map(index)
    keep = cols.notna().to_numpy()
    rows = keys.get_indexer(pd.MultiIndex.from_frame(sub[[subject_col, visit_col]]))
    matrix[rows[keep], cols[keep].astype(int).to_numpy()] = 1.0
    return matrix


def _phi_upper(matrix: np.ndarray) -> np.ndarray:
    """Upper triangle of the pairwise phi coefficients of a 0/1 matrix."""
    n = max(matrix.shape[0], 1)
    joint = (matrix.T @ matrix) / n
    p = matrix.mean(0) if matrix.shape[0] else np.zeros(matrix.shape[1])
    den = np.sqrt(np.outer(p * (1 - p), p * (1 - p)))
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (joint - np.outer(p, p)) / den
    phi[~np.isfinite(phi)] = np.nan
    return phi[np.triu_indices(matrix.shape[1], k=1)]


def visit_cooccurrence_score(
    real_ehr: pd.DataFrame,
    syn_ehr: pd.DataFrame,
    subject_col: str = "id",
    visit_col: str = "time",
    code_col: str = "visit_codes",
    top_k: int = 200,
) -> float:
    """Rate-controlled agreement of within-visit code co-occurrence.

    For the ``top_k`` codes most frequent in real visits, the phi coefficient
    of every code pair is computed over visits (one row per patient and
    visit) in each cohort. The score is the Pearson correlation between the
    real and the synthetic phi coefficients over all pairs.

    Phi removes each code's own rate, so a generator that reproduces every
    code's frequency exactly but draws a visit's codes independently has phi
    near 0 for all pairs and scores near 0, whatever its per-code metrics
    say.

    Scores are finite-sample estimates: compare cohorts of the same size, and
    score one real cohort against another for the attainable ceiling.

    Args:
        real_ehr: Real EHR dataframe, flat ``[id, time, visit_codes, labels]``
            (one row per patient, visit and code).
        syn_ehr: Synthetic EHR dataframe; same schema.
        subject_col: Column name for patient identifiers.
        visit_col: Column name for the visit index.
        code_col: Column name for the medical codes (one code per row).
        top_k: Number of most frequent real codes to score.

    Returns:
        The Pearson correlation in ``[-1, 1]``, or ``nan`` when fewer than
        three code pairs have a defined phi in both cohorts.

    Examples:
        >>> import pandas as pd
        >>> real = pd.DataFrame({
        ...     "id": [0, 0, 1, 1, 2, 3, 4, 4, 4],
        ...     "time": [0, 0, 0, 0, 0, 0, 0, 0, 0],
        ...     "visit_codes": ["A", "B", "A", "B", "C", "C", "A", "B", "C"],
        ... })
        >>> round(visit_cooccurrence_score(real, real), 6)
        1.0
    """
    visits = real_ehr[[subject_col, visit_col, code_col]].drop_duplicates()
    freq = visits.groupby(code_col).size().reset_index(name="n")
    freq[code_col] = freq[code_col].astype(str)
    freq = freq.sort_values(["n", code_col], ascending=[False, True])
    codes = freq[code_col].head(int(top_k)).tolist()
    if len(codes) < 2:
        return float("nan")
    columns = (subject_col, visit_col, code_col)
    phi_real = _phi_upper(_visit_matrix(real_ehr, codes, *columns))
    phi_syn = _phi_upper(_visit_matrix(syn_ehr, codes, *columns))
    ok = np.isfinite(phi_real) & np.isfinite(phi_syn)
    if ok.sum() < 3 or phi_real[ok].std() < 1e-12 or phi_syn[ok].std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(phi_real[ok], phi_syn[ok])[0, 1])


def read_step_budget(
    steps: Sequence[float],
    scores: Sequence[float],
    target: float = 0.95,
    forms: Sequence[str] = ("coverage", "power", "exponential"),
) -> Dict[str, object]:
    """Reads the decoding-step budget off a saturating curve fitted to the scores.

    The scores are normalised between the first grid point (normally one step)
    and the last (normally full sequential decoding)::

        recovery(K) = (score(K) - score(first)) / (score(last) - score(first))

    A threshold crossing read straight off a few seeds lands on a grid point
    and flips with seed noise, so a saturating curve is fitted through all the
    points and the budget is where that curve first reaches ``target``. Three
    curve forms are fitted by least squares and the one with the lowest fit
    error is used, with ``m`` the last step count::

        coverage:     1 - (1 - (K - 1) / (m - 1)) ** b
        power:        1 - c * K ** (-a)
        exponential:  1 - exp(-(K - 1) / k)

    Args:
        steps: Increasing step counts, e.g. ``[1, 2, 4, 8, 39]``. Use the
            largest visit length for full sequential decoding.
        scores: The score at each step count (e.g. from
            :func:`visit_cooccurrence_score`), ideally a mean over seeds.
        target: Share of the one-step-to-full gap to recover, in ``(0, 1]``.
        forms: Curve forms to fit; any of ``"coverage"``, ``"power"``,
            ``"exponential"``.

    Returns:
        Dict with ``budget`` (the step count; ``nan`` if the curve is flat or
        no form could be fitted; the last step count if the fitted curve never
        reaches the target), ``recovery`` (the normalised curve, a list
        aligned with ``steps``), ``form`` (the winning curve form, or
        ``None``) and ``fits`` (per form: ``params``, ``rmse``, ``budget``).

    Raises:
        ValueError: If the inputs differ in length, hold fewer than two
            points, ``steps`` is not strictly increasing and positive, or a
            form is unknown.

    Examples:
        >>> import numpy as np
        >>> ks = [1, 2, 4, 8, 16]
        >>> scores = [float(1 - np.exp(-(k - 1) / 2.0)) for k in ks]
        >>> out = read_step_budget(ks, scores, target=0.9)
        >>> out["form"], round(out["budget"], 1)
        ('exponential', 5.6)
    """
    from scipy.optimize import curve_fit

    ks = np.asarray(list(steps), dtype=np.float64)
    q = np.asarray(list(scores), dtype=np.float64)
    if ks.shape != q.shape or ks.size < 2:
        raise ValueError("steps and scores need the same length, at least 2")
    if np.any(ks <= 0) or np.any(np.diff(ks) <= 0):
        raise ValueError("steps must be positive and strictly increasing")
    m = float(ks[-1])
    models = {
        "coverage": (lambda K, b: 1 - (1 - (K - 1) / (m - 1)) ** b, [1.0]),
        "power": (lambda K, c, a: 1 - c * K ** (-a), [1.0, 1.0]),
        "exponential": (lambda K, k: 1 - np.exp(-(K - 1) / k), [2.0]),
    }
    unknown = [name for name in forms if name not in models]
    if unknown:
        raise ValueError(f"unknown curve forms: {unknown}")
    span = q[-1] - q[0]
    if not np.isfinite(span) or abs(span) < 1e-12:
        return {"budget": float("nan"), "recovery": [], "form": None, "fits": {}}
    recovery = (q - q[0]) / span
    grid = np.linspace(1.0, m, 4000)
    fits: Dict[str, Dict[str, object]] = {}
    best: Optional[str] = None
    best_err = np.inf
    for name in forms:
        curve, start = models[name]
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                params, _ = curve_fit(curve, ks, recovery, p0=start, maxfev=20000)
                err = float(np.sqrt(np.mean((curve(ks, *params) - recovery) ** 2)))
                hit = grid[curve(grid, *params) >= target]
        except (RuntimeError, ValueError, TypeError):
            continue
        if not np.isfinite(err):
            continue
        fits[name] = {
            "params": [float(x) for x in params],
            "rmse": err,
            "budget": float(hit[0]) if hit.size else m,
        }
        if err < best_err:
            best, best_err = name, err
    out: Dict[str, object] = {
        "budget": float(fits[best]["budget"]) if best else float("nan"),
        "recovery": [float(r) for r in recovery],
        "form": best,
        "fits": fits,
    }
    return out
