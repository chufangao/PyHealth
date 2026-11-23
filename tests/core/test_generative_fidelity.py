import math
import unittest

import numpy as np
import pandas as pd

from pyhealth.metrics.generative import (
    compute_cooccurrence_metrics,
    compute_fidelity_metrics,
    compute_prevalence_jaccard,
    compute_record_shape,
    compute_tail_mass,
    evaluate_synthetic_ehr,
)


def _frame(patients):
    """Flat [id, time, visit_codes, labels] frame from {id: [[code, ...], ...]}."""
    rows = [
        {"id": pid, "time": t, "visit_codes": code, "labels": 0}
        for pid, visits in patients.items()
        for t, visit in enumerate(visits)
        for code in visit
    ]
    return pd.DataFrame(rows, columns=["id", "time", "visit_codes", "labels"])


def _cohort(n, seed, dependent):
    """n single-visit patients over codes A..F. If ``dependent``, B copies A
    and D copies C; otherwise all codes are independent with the same rates."""
    rng = np.random.default_rng(seed)
    patients = {}
    for i in range(n):
        a, c = rng.random() < 0.5, rng.random() < 0.3
        b = a if dependent else rng.random() < 0.5
        d = c if dependent else rng.random() < 0.3
        e, f = rng.random() < 0.6, rng.random() < 0.2
        codes = [x for x, on in zip("ABCDEF", (a, b, c, d, e, f)) if on]
        patients[i] = [codes or ["Z"]]
    return _frame(patients)


class TestGenerativeFidelity(unittest.TestCase):
    """Fidelity metrics on hand-checkable cohorts."""

    def setUp(self):
        self.real = _frame({0: [["A", "B"], ["A"]], 1: [["A"]], 2: [["B", "C"]]})
        self.syn = _frame({0: [["A"]], 1: [["A"]], 2: [["D"]], 3: [["B"]]})

    def test_prevalence_jaccard(self):
        # real: A 2/3, B 2/3, C 1/3; syn: A 1/2, B 1/4, D 1/4
        expected = (1 / 2 + 1 / 4) / (2 / 3 + 2 / 3 + 1 / 3 + 1 / 4)
        got = compute_prevalence_jaccard(self.real, self.syn)["Prevalence_Jaccard"]
        self.assertAlmostEqual(got, expected)
        same = compute_prevalence_jaccard(self.real, self.real)
        self.assertAlmostEqual(same["Prevalence_Jaccard"], 1.0)
        empty = self.real.iloc[0:0]
        self.assertEqual(
            compute_prevalence_jaccard(empty, empty)["Prevalence_Jaccard"], 0.0
        )

    def test_tail_mass(self):
        strata = (("bot50", 0, 50), ("full", 0, 100))
        table = compute_tail_mass(self.real, self.syn, strata=strata)
        table = table.set_index("stratum")
        # Real codes ranked rarest first: C (1/3), A (2/3), B (2/3); the
        # synthetic-only code D is not ranked. int(3 * 0.5) = 1 code in bot50.
        self.assertEqual(table.loc["bot50", "n_codes"], 1)
        self.assertEqual(table.loc["bot50", "n_codes_emitted"], 0)
        self.assertAlmostEqual(table.loc["bot50", "mass_ratio"], 0.0)
        self.assertEqual(table.loc["full", "n_codes"], 3)
        self.assertAlmostEqual(table.loc["full", "real_mass"], 5 / 3)
        self.assertAlmostEqual(table.loc["full", "syn_mass"], 3 / 4)
        self.assertAlmostEqual(table.loc["full", "under_mass"], 5 / 3 - 3 / 4)
        self.assertAlmostEqual(table.loc["full", "over_mass"], 0.0)
        default = compute_tail_mass(self.real, self.real).set_index("stratum")
        self.assertAlmostEqual(default.loc["full", "mass_ratio"], 1.0)

    def test_record_shape(self):
        shape = compute_record_shape(self.real, self.syn)
        self.assertAlmostEqual(shape["VisitsPerPatient_Real"], 4 / 3)
        self.assertAlmostEqual(shape["CodesPerVisit_Real"], (2 + 1 + 1 + 2) / 4)
        self.assertAlmostEqual(shape["CodesPerPatient_Real"], (2 + 1 + 2) / 3)
        self.assertAlmostEqual(shape["VisitsPerPatient_Syn"], 1.0)
        self.assertAlmostEqual(shape["CodesPerVisit_Syn"], 1.0)

    def test_cooccurrence_separates_dependence_from_marginals(self):
        real = _cohort(600, seed=0, dependent=True)
        faithful = _cohort(600, seed=1, dependent=True)
        independent = _cohort(600, seed=2, dependent=False)
        good = compute_cooccurrence_metrics(real, faithful, top_k=6, pairs_k=6)
        bad = compute_cooccurrence_metrics(real, independent, top_k=6, pairs_k=6)
        # Same marginals in both, but only the faithful cohort keeps the pairs.
        self.assertGreater(good["Phi_Pearson"], 0.95)
        self.assertLess(bad["Phi_Pearson"], 0.5)
        self.assertLess(good["Phi_MAE"], bad["Phi_MAE"])
        self.assertLess(good["LogOR_MAE"], bad["LogOR_MAE"])
        self.assertLess(good["CondPrev_MAE"], bad["CondPrev_MAE"])
        # The independent cohort sits at the independence reference.
        self.assertAlmostEqual(
            bad["LogOR_MAE"], bad["LogOR_MAE_Independent"], delta=0.6
        )
        self.assertGreater(good["Cooccurrence_Pearson"], bad["Cooccurrence_Pearson"])

    def test_cooccurrence_explicit_codes_and_degenerate_input(self):
        real = _cohort(200, seed=0, dependent=True)
        out = compute_cooccurrence_metrics(real, real, codes=["C", "D", "F"])
        self.assertAlmostEqual(out["Phi_MAE"], 0.0)
        self.assertAlmostEqual(out["CondPrev_MAE"], 0.0)
        tiny = compute_cooccurrence_metrics(self.real, self.syn, top_k=2)
        self.assertTrue(math.isnan(tiny["Phi_Pearson"]))

    def test_fidelity_bundle_and_entry_point(self):
        scores = compute_fidelity_metrics(self.real, self.syn)
        for key in (
            "Prevalence_Jaccard",
            "MassRatio_bot50",
            "MassRatio_full",
            "Phi_Pearson",
            "CodesPerVisit_Syn",
        ):
            self.assertIn(key, scores)
        merged = evaluate_synthetic_ehr(
            self.real, self.real, self.syn, metrics="fidelity"
        )
        self.assertEqual(set(merged), set(scores))
        self.assertEqual(
            merged["Prevalence_Jaccard"], (scores["Prevalence_Jaccard"], 0.0)
        )
        with self.assertRaises(ValueError):
            evaluate_synthetic_ehr(self.real, self.real, self.syn, metrics="bad")


if __name__ == "__main__":
    unittest.main()
