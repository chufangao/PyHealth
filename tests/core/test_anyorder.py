import math
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.metrics.generative import read_step_budget, visit_cooccurrence_score
from pyhealth.models import AnyOrderEHR
from pyhealth.models.generators.anyorder import (
    AnyOrderCodeHead,
    HistoryEncoder,
    block_sizes,
    gumbel_top_b,
    mask_emitted,
)


class TestSchedule(unittest.TestCase):
    """Block schedule and the sampling primitives."""

    def test_block_sizes(self):
        self.assertEqual(block_sizes(11, 3), [4, 4, 3])
        self.assertEqual(block_sizes(5, 1), [5])
        self.assertEqual(block_sizes(5, 9), [1, 1, 1, 1, 1])  # clamped to m
        self.assertEqual(block_sizes(3, None), [1, 1, 1])
        self.assertEqual(block_sizes(0, 4), [])
        for m in range(1, 20):
            for k in range(1, 25):
                sizes = block_sizes(m, k)
                self.assertEqual(sum(sizes), m)
                self.assertEqual(len(sizes), min(k, m))
                self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_gumbel_top_b_draws_distinct_allowed_codes(self):
        gen = torch.Generator().manual_seed(0)
        logits = torch.zeros(64, 10)
        logits[:, 3] = float("-inf")
        pick = gumbel_top_b(logits, 5, gen)
        self.assertEqual(pick.shape, (64, 5))
        for row in pick.tolist():
            self.assertEqual(len(set(row)), 5)
            self.assertNotIn(3, row)

    def test_gumbel_top_b_follows_the_logits(self):
        gen = torch.Generator().manual_seed(0)
        logits = torch.tensor([[4.0, 0.0, 0.0, 0.0]]).repeat(2000, 1)
        first = gumbel_top_b(logits, 1, gen).flatten()
        share = float((first == 0).float().mean())
        expected = math.exp(4.0) / (math.exp(4.0) + 3)
        self.assertAlmostEqual(share, expected, delta=0.03)

    def test_mask_emitted_ignores_padding(self):
        # A padded slot must not erase the exclusion of code 0.
        emitted = torch.tensor([[0, 2], [1, 0]])
        mask = torch.tensor([[True, False], [True, False]])
        out = mask_emitted(torch.zeros(2, 3), emitted, mask)
        self.assertEqual(out[0].tolist(), [float("-inf"), 0.0, 0.0])
        self.assertEqual(out[1].tolist(), [0.0, float("-inf"), 0.0])
        same = torch.zeros(2, 3)
        self.assertTrue(torch.equal(mask_emitted(same, None, mask), same))


class TestModules(unittest.TestCase):
    """Structural properties the step-count comparison relies on."""

    def test_code_head_is_invariant_to_emitted_order(self):
        torch.manual_seed(0)
        head = AnyOrderCodeHead(dim=16, n_codes=12, n_layers=2, n_heads=2, dropout=0.0)
        head.eval()
        context = torch.randn(3, 16)
        emitted = torch.tensor([[1, 5, 7], [2, 3, 12], [4, 12, 12]])
        mask = emitted < 12
        perm = [2, 0, 1]
        with torch.no_grad():
            a = head(context, emitted, mask)
            b = head(context, emitted[:, perm], mask[:, perm])
        self.assertTrue(torch.allclose(a, b, atol=1e-5))
        self.assertEqual(a.shape, (3, 12))

    def test_history_encoder_is_strictly_causal(self):
        torch.manual_seed(0)
        enc = HistoryEncoder(dim=16, n_layers=2, n_heads=2, dropout=0.0, max_visits=6)
        enc.eval()
        visits = torch.randn(2, 4, 16)
        mask = torch.ones(2, 4, dtype=torch.bool)
        changed = visits.clone()
        # Perturb visit 2 (not by a constant: layer norm removes a uniform shift).
        changed[:, 2] = torch.randn(2, 16)
        with torch.no_grad():
            a, b = enc(visits, mask), enc(changed, mask)
        self.assertEqual(a.shape, (2, 5, 16))
        # Position t summarises visits before t: positions 0..2 cannot see visit 2.
        self.assertTrue(torch.allclose(a[:, :3], b[:, :3], atol=1e-5))
        self.assertFalse(torch.allclose(a[:, 3:], b[:, 3:], atol=1e-5))


class TestAnyOrderEHR(unittest.TestCase):
    """Test cases for the AnyOrderEHR synthetic-EHR generator."""

    def setUp(self):
        """Set up a synthetic generative dataset (no labels) and a tiny model."""
        self.samples = [
            {"patient_id": "patient-0", "visits": [["A05B", "A05C"], ["A11D"], ["C129"]]},
            {"patient_id": "patient-1", "visits": [["A05B"], ["A04A", "B035"]]},
            {"patient_id": "patient-2", "visits": [["C129", "A11D"], ["A05C"], ["A04A"]]},
            {"patient_id": "patient-3", "visits": [["B035"], ["A05B", "C129"]]},
        ]
        self.codes = {"A05B", "A05C", "A11D", "C129", "A04A", "B035"}
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"visits": "nested_sequence"},
            output_schema={},
            dataset_name="test_anyorder",
        )
        torch.manual_seed(0)
        self.model = self._model()

    def _model(self, **kwargs):
        config = dict(
            embed_dim=16,
            n_heads=2,
            n_layers=1,
            head_layers=1,
            max_visits=4,
            max_codes=8,
            batch_size=2,
            epochs=1,
        )
        config.update(kwargs)
        return AnyOrderEHR(dataset=self.dataset, **config)

    def test_model_initialization(self):
        """Vocab is derived from the processor; generation is unconditional."""
        self.assertIsInstance(self.model, AnyOrderEHR)
        self.assertEqual(self.model.feature_keys, ["visits"])
        self.assertEqual(self.model.label_keys, [])
        proc_vocab = self.dataset.input_processors["visits"].vocab_size()
        self.assertEqual(self.model.n_codes, proc_vocab)
        self.assertEqual(self.model.n_emittable, len(self.codes))

    def test_rejects_a_dataset_without_nested_visits(self):
        flat = create_sample_dataset(
            samples=[{"patient_id": "p", "visits": ["A", "B"]}],
            input_schema={"visits": "multi_hot"},
            output_schema={},
            dataset_name="test_anyorder_flat",
        )
        with self.assertRaises(ValueError):
            AnyOrderEHR(dataset=flat, embed_dim=16, n_heads=2)

    def test_encode_visits(self):
        batch = next(iter(get_dataloader(self.dataset, batch_size=4)))
        codes, counts, visit_mask = self.model._encode_visits(batch["visits"])
        self.assertEqual(counts.tolist(), [[2, 1, 1], [1, 2, 0], [2, 1, 1], [1, 2, 0]])
        self.assertTrue(torch.equal(visit_mask, counts > 0))
        self.assertEqual(codes.shape, (4, 3, 2))
        # Padding slots hold the model's own padding index.
        self.assertTrue(bool((codes[~visit_mask] == self.model.n_codes).all()))

    def test_forward_and_backward(self):
        batch = next(iter(get_dataloader(self.dataset, batch_size=4)))
        out = self.model(**batch)
        for key in ("loss", "loss_codes", "loss_count", "loss_continue"):
            self.assertTrue(torch.isfinite(out[key]), key)
        self.assertAlmostEqual(
            float(out["loss"]),
            float(out["loss_codes"] + out["loss_count"] + out["loss_continue"]),
            places=4,
        )
        out["loss"].backward()
        grads = [p.grad for p in self.model.parameters() if p.requires_grad]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in grads))
        self.assertTrue(all(g is None or torch.isfinite(g).all() for g in grads))

    def _check_patients(self, patients, n):
        self.assertEqual(len(patients), n)
        for i, patient in enumerate(patients):
            self.assertEqual(patient["patient_id"], f"synthetic_{i}")
            self.assertGreaterEqual(len(patient["visits"]), 1)
            self.assertLessEqual(len(patient["visits"]), self.model.max_visits)
            for visit in patient["visits"]:
                self.assertGreaterEqual(len(visit), 1)
                self.assertEqual(len(set(visit)), len(visit))  # a visit is a set
                self.assertTrue(set(visit) <= self.codes)  # never <pad> or <unk>

    def test_generate_at_every_step_count(self):
        for steps in (1, 2, 3, None):
            patients = self.model.generate(20, steps=steps, device="cpu", seed=0)
            self._check_patients(patients, 20)
            stats = self.model.generation_stats_
            self.assertGreaterEqual(stats["mean_codes"], 1.0)
            if steps == 1:
                self.assertEqual(stats["mean_steps"], 1.0)
            elif steps is None:
                self.assertAlmostEqual(stats["mean_steps"], stats["mean_codes"])
            else:
                self.assertLessEqual(stats["mean_steps"], steps)

    def test_generate_is_reproducible_and_batched(self):
        a = self.model.generate(9, steps=2, device="cpu", seed=5, batch_size=4)
        b = self.model.generate(9, steps=2, device="cpu", seed=5, batch_size=4)
        self.assertEqual(a, b)
        self._check_patients(a, 9)

    def test_first_visit_code_count_does_not_depend_on_steps(self):
        one = self.model.generate(30, steps=1, device="cpu", seed=7)
        full = self.model.generate(30, steps=None, device="cpu", seed=7)
        self.assertEqual(
            [len(p["visits"][0]) for p in one], [len(p["visits"][0]) for p in full]
        )

    def test_generate_rejects_a_non_positive_step_count(self):
        with self.assertRaises(ValueError):
            self.model.generate(2, steps=0, device="cpu")

    def test_train_model_saves_and_reloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model(save_dir=tmp)
            model.train_model(self.dataset, val_dataset=self.dataset, device="cpu")
            path = os.path.join(tmp, AnyOrderEHR.CHECKPOINT_NAME)
            self.assertTrue(os.path.exists(path))
            self.assertFalse(model.training)
            clone = self._model(save_dir=tmp)
            clone.load_model(path)
            a = model.generate(4, steps=2, device="cpu", seed=1)
            b = clone.generate(4, steps=2, device="cpu", seed=1)
            self.assertEqual(a, b)

    def test_train_model_without_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = self._model(save_dir=tmp)
            model.train_model(self.dataset, device="cpu")
            self.assertTrue(
                os.path.exists(os.path.join(tmp, AnyOrderEHR.CHECKPOINT_NAME))
            )


def _frame(visits):
    """Flat frame from a list of code lists, one single-visit patient each."""
    rows = [
        {"id": i, "time": 0, "visit_codes": code, "labels": 0}
        for i, codes in enumerate(visits)
        for code in codes
    ]
    return pd.DataFrame(rows, columns=["id", "time", "visit_codes", "labels"])


class TestStepBudget(unittest.TestCase):
    """The co-occurrence score and the budget reader."""

    def _cohort(self, n, seed, dependent):
        """A and B always together, C and D always together; or independent
        codes at the same rates."""
        rng = np.random.default_rng(seed)
        visits = []
        for _ in range(n):
            ab, cd = rng.random() < 0.5, rng.random() < 0.4
            a, c = ab, cd
            b = ab if dependent else rng.random() < 0.5
            d = cd if dependent else rng.random() < 0.4
            e = rng.random() < 0.3
            codes = [x for x, on in zip("ABCDE", (a, b, c, d, e)) if on]
            visits.append(codes or ["Z"])
        return _frame(visits)

    def test_score_separates_dependence_from_rates(self):
        real = self._cohort(800, 0, dependent=True)
        faithful = self._cohort(800, 1, dependent=True)
        independent = self._cohort(800, 2, dependent=False)
        self.assertAlmostEqual(visit_cooccurrence_score(real, real), 1.0, places=6)
        self.assertGreater(visit_cooccurrence_score(real, faithful), 0.95)
        self.assertLess(visit_cooccurrence_score(real, independent), 0.5)

    def test_score_is_visit_level(self):
        # One patient with codes A and B in different visits: no co-occurrence.
        codes = ["A", "B", "A", "B", "C", "C"]
        ids = [0, 0, 1, 1, 2, 3]
        apart = pd.DataFrame(
            {"id": ids, "time": [0, 1, 0, 1, 0, 0], "visit_codes": codes}
        )
        together = pd.DataFrame(
            {"id": ids, "time": [0, 0, 0, 0, 0, 0], "visit_codes": codes}
        )
        score = visit_cooccurrence_score(together, apart, top_k=3)
        self.assertTrue(math.isnan(score) or score < 0.5)

    def test_score_degenerate_inputs(self):
        one = _frame([["A"], ["A"]])
        self.assertTrue(math.isnan(visit_cooccurrence_score(one, one)))

    def test_read_step_budget(self):
        # A curve of a known form is recovered, with its exact budget.
        ks = [1, 2, 4, 8, 16]
        scores = [0.2 + 0.6 * (1 - math.exp(-(k - 1) / 2.0)) for k in ks]
        out = read_step_budget(ks, scores, target=0.9)
        self.assertEqual(out["form"], "exponential")
        self.assertAlmostEqual(out["budget"], 1 - 2.0 * math.log(0.1), places=2)
        self.assertAlmostEqual(out["recovery"][0], 0.0)
        self.assertAlmostEqual(out["recovery"][-1], 1.0)
        self.assertEqual(set(out["fits"]), {"coverage", "power", "exponential"})
        # A stricter target never needs fewer steps.
        strict = read_step_budget(ks, scores, target=0.99)
        self.assertGreaterEqual(strict["budget"], out["budget"])
        # The reading never exceeds the last step count.
        late = read_step_budget([1, 2, 16], [0.0, 0.1, 1.0], target=0.99)
        self.assertLessEqual(late["budget"], 16.0)
        self.assertGreater(late["budget"], 2.0)
        # Restricting the forms restricts the winner.
        one = read_step_budget(ks, scores, target=0.9, forms=("power",))
        self.assertEqual(one["form"], "power")

    def test_read_step_budget_flat_or_unreached(self):
        flat = read_step_budget([1, 2, 4], [0.5, 0.5, 0.5])
        self.assertTrue(math.isnan(flat["budget"]))
        self.assertIsNone(flat["form"])

    def test_read_step_budget_validates_input(self):
        with self.assertRaises(ValueError):
            read_step_budget([1], [0.5])
        with self.assertRaises(ValueError):
            read_step_budget([1, 2], [0.5])
        with self.assertRaises(ValueError):
            read_step_budget([2, 1], [0.1, 0.9])
        with self.assertRaises(ValueError):
            read_step_budget([0, 1], [0.1, 0.9])
        with self.assertRaises(ValueError):
            read_step_budget([1, 2, 4], [0.1, 0.5, 0.9], forms=("spline",))


if __name__ == "__main__":
    unittest.main()
