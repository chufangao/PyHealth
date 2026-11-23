"""Statistical-fidelity metrics for synthetic EHR data.

Author: Chufan Gao
Paper: Training-free prevalence calibration for synthetic-EHR generators.

These complement :func:`~pyhealth.metrics.generative.compute_prevalence_metrics`
(R-squared, Pearson, RMSE of per-code prevalence) with statistics that stay
informative where a correlation does not:

    - Prevalence Jaccard: weighted Jaccard similarity of the per-code
      prevalence vectors, defined on rare-code strata where one vector is
      almost all zero.
    - Tail mass: prevalence mass per rarity stratum, synthetic over real. A
      single rare code cannot be resolved in a finite synthetic cohort, but
      the pooled mass of a stratum can.
    - Co-occurrence: agreement of code-pair structure (raw co-occurrence,
      marginal-controlled phi, log-odds ratios, conditional prevalence). A
      method that fixes marginals by editing codes independently leaves the
      marginals right and these wrong.
    - Record shape: visits per patient and codes per visit.

All functions read the flat ``[id, time, visit_codes, labels]`` dataframes used
by the rest of :mod:`pyhealth.metrics.generative` (one row per patient, visit
and code). Prevalence is patient-level: the fraction of patients carrying a
code at least once.
"""

import logging
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "compute_prevalence_jaccard",
    "compute_tail_mass",
    "compute_cooccurrence_metrics",
    "compute_record_shape",
    "compute_fidelity_metrics",
]

DEFAULT_STRATA: Tuple[Tuple[str, float, float], ...] = (
    ("bot1", 0, 1),
    ("bot5", 0, 5),
    ("bot10", 0, 10),
    ("bot25", 0, 25),
    ("bot50", 0, 50),
    ("mid25_75", 25, 75),
    ("top25", 75, 100),
    ("full", 0, 100),
)


def _prevalence(ehr: pd.DataFrame, subject_col: str, code_col: str) -> pd.Series:
    """Patient-level prevalence of every code in a flat EHR frame."""
    n = ehr[subject_col].nunique()
    if n == 0:
        return pd.Series(dtype=np.float64)
    return ehr.groupby(code_col)[subject_col].nunique() / n


def _aligned_prevalence(
    real_ehr: pd.DataFrame, syn_ehr: pd.DataFrame, subject_col: str, code_col: str
) -> pd.DataFrame:
    """Real and synthetic prevalence over the union of their codes."""
    frame = pd.DataFrame(
        {
            "real": _prevalence(real_ehr, subject_col, code_col),
            "syn": _prevalence(syn_ehr, subject_col, code_col),
        }
    ).fillna(0.0)
    frame.index = frame.index.astype(str)
    return frame


def compute_prevalence_jaccard(
    real_ehr: pd.DataFrame,
    syn_ehr: pd.DataFrame,
    subject_col: str = "id",
    code_col: str = "visit_codes",
) -> Dict[str, float]:
    """Weighted Jaccard similarity of real and synthetic code prevalence.

    ``sum_c min(real_c, syn_c) / sum_c max(real_c, syn_c)`` over the union of
    codes: 1 when the two prevalence vectors agree code by code, 0 when the
    cohorts share no code.

    Args:
        real_ehr: Real EHR dataframe, flat ``[id, time, visit_codes, labels]``.
        syn_ehr: Synthetic EHR dataframe; same schema.
        subject_col: Column name for patient identifiers.
        code_col: Column name for the medical codes (one code per row).

    Returns:
        ``{"Prevalence_Jaccard": value}`` with the value in ``[0, 1]``.

    Examples:
        >>> import pandas as pd
        >>> real = pd.DataFrame({"id": [0, 1], "visit_codes": ["A", "A"]})
        >>> syn = pd.DataFrame({"id": [0, 1], "visit_codes": ["A", "B"]})
        >>> compute_prevalence_jaccard(real, syn)["Prevalence_Jaccard"]
        0.3333333333333333
    """
    frame = _aligned_prevalence(real_ehr, syn_ehr, subject_col, code_col)
    den = float(np.maximum(frame["real"], frame["syn"]).sum())
    num = float(np.minimum(frame["real"], frame["syn"]).sum())
    return {"Prevalence_Jaccard": num / den if den > 0 else 0.0}


def compute_tail_mass(
    real_ehr: pd.DataFrame,
    syn_ehr: pd.DataFrame,
    subject_col: str = "id",
    code_col: str = "visit_codes",
    strata: Sequence[Tuple[str, float, float]] = DEFAULT_STRATA,
) -> pd.DataFrame:
    """Prevalence mass per rarity stratum, synthetic against real.

    Real codes are ranked from rarest to most common by real prevalence, and a
    stratum ``(name, lo, hi)`` is the codes between the ``lo``-th and
    ``hi``-th percentile of that ranking. For each stratum the function
    reports the summed prevalence of its codes in both cohorts. A mass ratio
    below 1 means the generator under-emits that part of the vocabulary, above
    1 that it over-emits it.

    Args:
        real_ehr: Real EHR dataframe, flat ``[id, time, visit_codes, labels]``.
            Codes that occur only in ``syn_ehr`` are not ranked.
        syn_ehr: Synthetic EHR dataframe; same schema.
        subject_col: Column name for patient identifiers.
        code_col: Column name for the medical codes (one code per row).
        strata: ``(name, lower percentile, upper percentile)`` triples.

    Returns:
        One row per stratum with columns ``stratum``, ``n_codes``,
        ``n_codes_emitted`` (codes of the stratum present in ``syn_ehr``),
        ``real_mass``, ``syn_mass``, ``mass_ratio``, ``under_mass`` and
        ``over_mass`` (the per-code shortfall and excess, summed).

    Examples:
        >>> table = compute_tail_mass(train_ehr, syn_ehr)  # doctest: +SKIP
        >>> table.set_index("stratum").loc["bot50", "mass_ratio"]  # doctest: +SKIP
    """
    frame = _aligned_prevalence(real_ehr, syn_ehr, subject_col, code_col)
    frame = frame[frame["real"] > 0]
    frame = frame.assign(code=frame.index).sort_values(["real", "code"])
    real = frame["real"].to_numpy()
    syn = frame["syn"].to_numpy()
    n = len(frame)
    rows = []
    for name, lo, hi in strata:
        i0, i1 = int(n * lo / 100), int(n * hi / 100)
        r, s = real[i0:i1], syn[i0:i1]
        diff = s - r
        real_mass, syn_mass = float(r.sum()), float(s.sum())
        rows.append(
            {
                "stratum": name,
                "n_codes": i1 - i0,
                "n_codes_emitted": int((s > 0).sum()),
                "real_mass": real_mass,
                "syn_mass": syn_mass,
                "mass_ratio": syn_mass / real_mass if real_mass > 0 else float("nan"),
                "under_mass": float(-diff[diff < 0].sum()),
                "over_mass": float(diff[diff > 0].sum()),
            }
        )
    return pd.DataFrame(rows)


def _incidence(
    ehr: pd.DataFrame, codes: Sequence[str], subject_col: str, code_col: str
) -> np.ndarray:
    """Dense patient-by-code 0/1 matrix over ``codes`` (patients with none of
    the codes keep an all-zero row)."""
    subjects = pd.Index(ehr[subject_col].unique())
    index = {c: j for j, c in enumerate(codes)}
    matrix = np.zeros((len(subjects), len(codes)), dtype=np.float64)
    sub = ehr[[subject_col, code_col]].drop_duplicates()
    cols = sub[code_col].astype(str).map(index)
    keep = cols.notna().to_numpy()
    rows = subjects.get_indexer(sub[subject_col])[keep]
    matrix[rows, cols[keep].astype(int).to_numpy()] = 1.0
    return matrix


def _upper(matrix: np.ndarray) -> np.ndarray:
    return matrix[np.triu_indices(matrix.shape[0], k=1)]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or a[ok].std() < 1e-12 or b[ok].std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def _phi(matrix: np.ndarray) -> np.ndarray:
    """Pairwise phi coefficients of the columns of a 0/1 matrix."""
    n = max(matrix.shape[0], 1)
    joint = (matrix.T @ matrix) / n
    p = matrix.mean(0) if matrix.shape[0] else np.zeros(matrix.shape[1])
    den = np.sqrt(np.outer(p * (1 - p), p * (1 - p)))
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (joint - np.outer(p, p)) / den
    phi[~np.isfinite(phi)] = np.nan
    return phi


def _pair_statistics(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Log-odds ratios (Haldane-corrected, upper triangle) and the conditional
    prevalence matrix ``P(b | a)`` (row ``a``, column ``b``)."""
    n = matrix.shape[0]
    n11 = matrix.T @ matrix
    n1 = matrix.sum(0)
    n10 = n1[:, None] - n11
    n01 = n1[None, :] - n11
    n00 = n - n11 - n10 - n01
    with np.errstate(divide="ignore", invalid="ignore"):
        log_or = np.log((n11 + 0.5) * (n00 + 0.5)) - np.log((n10 + 0.5) * (n01 + 0.5))
        cond = n11 / n1[:, None]
    cond[~np.isfinite(cond)] = np.nan
    return _upper(log_or), cond


def compute_cooccurrence_metrics(
    real_ehr: pd.DataFrame,
    syn_ehr: pd.DataFrame,
    subject_col: str = "id",
    code_col: str = "visit_codes",
    top_k: int = 200,
    pairs_k: int = 40,
    codes: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Agreement of code-pair structure between real and synthetic cohorts.

    Scored at the patient level over the ``top_k`` most prevalent real codes
    (or an explicit ``codes`` list, e.g. a rare-code band):

    - ``Cooccurrence_Pearson``: Pearson correlation of the pairwise joint
      prevalences ``P(i and j)``. Largely driven by the marginals.
    - ``Phi_Pearson`` / ``Phi_MAE``: agreement of the phi coefficients, which
      remove the marginals; this is the measure of dependence proper.
    - ``LogOR_Pearson`` / ``LogOR_MAE``: agreement of the log-odds ratios
      over the first ``pairs_k`` codes. ``LogOR_MAE_Independent`` is the MAE of
      a cohort with the right marginals and no dependence at all.
    - ``CondPrev_MAE``: mean absolute error of ``P(b | a)`` over the ordered
      pairs of the first ``pairs_k`` codes; ``CondPrev_MAE_Independent`` is the
      same for the independence cohort.

    Scoring one real cohort against another (e.g. train against test) gives
    the noise ceiling of every entry.

    Args:
        real_ehr: Real EHR dataframe, flat ``[id, time, visit_codes, labels]``.
        syn_ehr: Synthetic EHR dataframe; same schema.
        subject_col: Column name for patient identifiers.
        code_col: Column name for the medical codes (one code per row).
        top_k: Number of most prevalent real codes to score.
        pairs_k: Number of leading codes used for the log-odds and
            conditional-prevalence statistics.
        codes: Explicit code list to score instead of the ``top_k`` most
            prevalent; ordered so that the first ``pairs_k`` are the ones used
            for the pair statistics.

    Returns:
        Dictionary of the statistics above. Entries are ``nan`` when fewer
        than three finite pairs exist.

    Examples:
        >>> scores = compute_cooccurrence_metrics(test_ehr, syn_ehr)  # doctest: +SKIP
        >>> scores["Phi_Pearson"]  # doctest: +SKIP
    """
    if codes is None:
        prev = _prevalence(real_ehr, subject_col, code_col)
        prev.index = prev.index.astype(str)
        order = prev.reset_index()
        order.columns = ["code", "prev"]
        order = order.sort_values(["prev", "code"], ascending=[False, True])
        codes = order["code"].head(int(top_k)).tolist()
    codes = [str(c) for c in codes]
    real = _incidence(real_ehr, codes, subject_col, code_col)
    syn = _incidence(syn_ehr, codes, subject_col, code_col)

    n_real, n_syn = max(real.shape[0], 1), max(syn.shape[0], 1)
    phi_r, phi_s = _upper(_phi(real)), _upper(_phi(syn))
    finite = np.isfinite(phi_r) & np.isfinite(phi_s)

    k = min(int(pairs_k), len(codes))
    lo_r, cond_r = _pair_statistics(real[:, :k])
    lo_s, cond_s = _pair_statistics(syn[:, :k])
    off = ~np.eye(k, dtype=bool)
    ok = off & np.isfinite(cond_r) & np.isfinite(cond_s)
    marginal = np.repeat(real[:, :k].mean(0)[None, :], k, axis=0) if k else cond_r

    def _mean(values: np.ndarray) -> float:
        return float(np.mean(values)) if values.size else float("nan")

    return {
        "Cooccurrence_Pearson": _pearson(
            _upper(real.T @ real / n_real), _upper(syn.T @ syn / n_syn)
        ),
        "Phi_Pearson": _pearson(phi_r, phi_s),
        "Phi_MAE": _mean(np.abs(phi_r[finite] - phi_s[finite])),
        "LogOR_Pearson": _pearson(lo_r, lo_s),
        "LogOR_MAE": _mean(np.abs(lo_r - lo_s)),
        "LogOR_MAE_Independent": _mean(np.abs(lo_r)),
        "CondPrev_MAE": _mean(np.abs(cond_r[ok] - cond_s[ok])),
        "CondPrev_MAE_Independent": _mean(np.abs(cond_r[ok] - marginal[ok])),
    }


def compute_record_shape(
    real_ehr: pd.DataFrame,
    syn_ehr: pd.DataFrame,
    subject_col: str = "id",
    visit_col: str = "time",
    code_col: str = "visit_codes",
) -> Dict[str, float]:
    """Visits per patient and codes per visit, real against synthetic.

    A generator can match every code's patient-level prevalence with the
    wrong record shape (e.g. too many visits holding too few codes each);
    these four means expose that.

    Args:
        real_ehr: Real EHR dataframe, flat ``[id, time, visit_codes, labels]``.
        syn_ehr: Synthetic EHR dataframe; same schema.
        subject_col: Column name for patient identifiers.
        visit_col: Column name for the visit index.
        code_col: Column name for the medical codes (one code per row).

    Returns:
        Dictionary with ``VisitsPerPatient_Real``, ``VisitsPerPatient_Syn``,
        ``CodesPerVisit_Real``, ``CodesPerVisit_Syn``, ``CodesPerPatient_Real``
        and ``CodesPerPatient_Syn`` (distinct codes per patient).

    Examples:
        >>> import pandas as pd
        >>> ehr = pd.DataFrame(
        ...     {"id": [0, 0, 0], "time": [0, 0, 1], "visit_codes": ["A", "B", "A"]}
        ... )
        >>> shape = compute_record_shape(ehr, ehr)
        >>> shape["VisitsPerPatient_Real"], shape["CodesPerVisit_Real"]
        (2.0, 1.5)
    """

    def _shape(ehr: pd.DataFrame) -> Tuple[float, float, float]:
        if len(ehr) == 0:
            return 0.0, 0.0, 0.0
        visits = ehr.groupby(subject_col)[visit_col].nunique().mean()
        per_visit = ehr.groupby([subject_col, visit_col])[code_col].nunique().mean()
        per_patient = ehr.groupby(subject_col)[code_col].nunique().mean()
        return float(visits), float(per_visit), float(per_patient)

    real, syn = _shape(real_ehr), _shape(syn_ehr)
    return {
        "VisitsPerPatient_Real": real[0],
        "VisitsPerPatient_Syn": syn[0],
        "CodesPerVisit_Real": real[1],
        "CodesPerVisit_Syn": syn[1],
        "CodesPerPatient_Real": real[2],
        "CodesPerPatient_Syn": syn[2],
    }


def compute_fidelity_metrics(
    real_ehr: pd.DataFrame,
    syn_ehr: pd.DataFrame,
    subject_col: str = "id",
    visit_col: str = "time",
    code_col: str = "visit_codes",
    top_k: int = 200,
    pairs_k: int = 40,
) -> Dict[str, float]:
    """Runs every fidelity metric and returns one flat dictionary.

    Tail mass is flattened to ``MassRatio_<stratum>`` entries.

    Args:
        real_ehr: Real EHR dataframe, flat ``[id, time, visit_codes, labels]``.
        syn_ehr: Synthetic EHR dataframe; same schema.
        subject_col: Column name for patient identifiers.
        visit_col: Column name for the visit index.
        code_col: Column name for the medical codes (one code per row).
        top_k: Codes scored by :func:`compute_cooccurrence_metrics`.
        pairs_k: Leading codes used for its pair statistics.

    Returns:
        The union of :func:`compute_prevalence_jaccard`,
        :func:`compute_tail_mass` (as mass ratios),
        :func:`compute_cooccurrence_metrics` and :func:`compute_record_shape`.

    Examples:
        >>> scores = compute_fidelity_metrics(train_ehr, syn_ehr)  # doctest: +SKIP
        >>> scores["Prevalence_Jaccard"], scores["MassRatio_bot50"]  # doctest: +SKIP
    """
    logger.info("Computing fidelity metrics")
    out: Dict[str, float] = {}
    out.update(compute_prevalence_jaccard(real_ehr, syn_ehr, subject_col, code_col))
    tail = compute_tail_mass(real_ehr, syn_ehr, subject_col, code_col)
    for row in tail.itertuples(index=False):
        out[f"MassRatio_{row.stratum}"] = float(row.mass_ratio)
    out.update(
        compute_cooccurrence_metrics(
            real_ehr, syn_ehr, subject_col, code_col, top_k=top_k, pairs_k=pairs_k
        )
    )
    out.update(
        compute_record_shape(real_ehr, syn_ehr, subject_col, visit_col, code_col)
    )
    return out
