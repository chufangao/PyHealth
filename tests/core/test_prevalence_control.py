import unittest

import numpy as np
import scipy.sparse as sp

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import GPT2, HALO, MedGAN, PromptEHR
from pyhealth.models.generators.prevalence import (
    CGMCalibrator,
    CodeThinning,
    EmissionSpace,
    ImportanceResampler,
    LogitBiasCalibrator,
    ReferenceDecoding,
    RejectionSampler,
    StaticLogRatioBias,
    code_prevalence,
    density_ratio_weights,
    incidence_matrix,
    prevalence_jaccard,
    record_codes,
)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


class ToyGenerator:
    """Independent per-code Bernoulli generator with known emission logits.

    Code ``i`` is emitted with probability ``sigmoid(base[i] + logit_bias[slot])``
    into a single visit, so a bias of ``b`` moves a code's log-odds by exactly
    ``b`` and every method's expected behaviour can be written down.
    Slot 0 is a special token that carries no code.
    """

    def __init__(self, base_logits, seed=0, flat=False):
        self.base = np.asarray(base_logits, dtype=np.float64)
        self.codes = [f"C{i}" for i in range(len(self.base))]
        self.rng = np.random.default_rng(seed)
        self.flat = flat

    @property
    def space(self):
        slots = [i + 1 for i in range(len(self.codes))]
        return EmissionSpace(self.codes, slots, dim=len(self.codes) + 1)

    def generate(self, num_samples, device=None, logit_bias=None):
        logits = self.base.copy()
        if logit_bias is not None:
            bias = np.asarray(logit_bias, dtype=np.float64)
            assert bias.shape == (len(self.codes) + 1,)
            assert bias[0] == 0.0  # the special slot is never biased
            logits = logits + bias[1:]
        draws = self.rng.random((num_samples, len(self.codes))) < _sigmoid(logits)
        out = []
        for i, row in enumerate(draws):
            codes = [self.codes[j] for j in np.flatnonzero(row)]
            visits = codes if self.flat else ([codes] if codes else [])
            out.append({"patient_id": f"synthetic_{i}", "visits": visits})
        return out


class TestPrevalenceHelpers(unittest.TestCase):
    """Record parsing and the prevalence helpers."""

    def test_record_codes_nested_and_flat(self):
        self.assertEqual(record_codes({"visits": [["A", "B"], ["B"]]}), {"A", "B"})
        self.assertEqual(record_codes({"visits": ["A", "B"]}), {"A", "B"})
        self.assertEqual(record_codes({"visits": []}), set())

    def test_code_prevalence_is_patient_level(self):
        recs = [{"visits": [["A"], ["A", "B"]]}, {"visits": [["A"]]}]
        np.testing.assert_allclose(
            code_prevalence(recs, ["A", "B", "Z"]), [1.0, 0.5, 0.0]
        )
        np.testing.assert_allclose(code_prevalence([], ["A"]), [0.0])

    def test_prevalence_jaccard(self):
        a = np.array([0.2, 0.1])
        self.assertEqual(prevalence_jaccard(a, a), 1.0)
        self.assertAlmostEqual(prevalence_jaccard(a, np.array([0.1, 0.1])), 2 / 3)
        self.assertEqual(prevalence_jaccard(np.zeros(2), np.zeros(2)), 0.0)

    def test_emission_space_assemble(self):
        space = EmissionSpace(["A", "B"], [2, 3], dim=6)
        self.assertEqual(space.assemble([0.5, -1.0]).tolist(), [0, 0, 0.5, -1.0, 0, 0])
        with self.assertRaises(ValueError):
            space.assemble([1.0])
        with self.assertRaises(ValueError):
            EmissionSpace(["A"], [1, 2], dim=3)


class TestBiasMethods(unittest.TestCase):
    """The calibrated logit bias and the bias-based baselines."""

    def setUp(self):
        # over-emitted, under-emitted, on target, target-zero
        self.base = np.array([1.0, -3.0, -1.0, 0.0, -2.0])
        self.target_logits = np.array([-1.0, -1.0, -1.0, 0.0, -2.0])
        self.gen = ToyGenerator(self.base, seed=0)
        self.target = dict(zip(self.gen.codes, _sigmoid(self.target_logits)))
        self.target["C4"] = 0.0
        self.pi_star = np.array([self.target[c] for c in self.gen.codes])

    def test_reference_decoding_reports_draws(self):
        method = ReferenceDecoding(self.gen, space=self.gen.space).fit(self.target)
        out = method.generate(50)
        self.assertEqual(len(out), 50)
        self.assertEqual(method.report()["draws_consumed"], 50)
        self.assertEqual(method.report()["method"], "ReferenceDecoding")

    def test_generate_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            ReferenceDecoding(self.gen, space=self.gen.space).generate(2)

    def test_calibrator_reaches_the_target_in_both_directions(self):
        method = LogitBiasCalibrator(
            self.gen, n_cal=4000, n_rounds=6, eta=0.7, seed=0, space=self.gen.space
        ).fit(self.target)
        got = code_prevalence(method.generate(8000), self.gen.codes)
        ref = code_prevalence(self.gen.generate(8000), self.gen.codes)
        self.assertGreater(
            prevalence_jaccard(got, self.pi_star),
            prevalence_jaccard(ref, self.pi_star) + 0.2,
        )
        np.testing.assert_allclose(got[:4], self.pi_star[:4], atol=0.03)
        # The fitted bias recovers the known logit gap: down for the
        # over-emitter, up for the under-emitter, zero for the calibrated code.
        np.testing.assert_allclose(method.bias_[:4], [-2.0, 2.0, 0.0, 0.0], atol=0.25)
        report = method.report()
        self.assertEqual(report["draws_consumed"], 6 * 4000 + 8000)
        self.assertEqual(len(report["trace"]), 6)
        self.assertLess(report["trace"][-1]["l1"], report["trace"][0]["l1"])

    def test_zero_target_code_is_pinned_to_the_clamp(self):
        method = LogitBiasCalibrator(
            self.gen, n_cal=200, n_rounds=2, clamp=3.0, space=self.gen.space
        ).fit(self.target)
        self.assertEqual(float(method.bias_[4]), -3.0)
        self.assertTrue(np.all(np.abs(method.bias_) <= 3.0))

    def test_target_from_records(self):
        records = [{"visits": [["C0"]]}, {"visits": [["C0", "C1"]]}]
        method = ReferenceDecoding(self.gen, space=self.gen.space).fit(records)
        np.testing.assert_allclose(method.target_, [1.0, 0.5, 0.0, 0.0, 0.0])

    def test_excluded_codes_keep_zero_bias(self):
        method = LogitBiasCalibrator(
            self.gen,
            n_cal=500,
            n_rounds=2,
            exclude_codes=["C0"],
            space=self.gen.space,
        ).fit(self.target)
        self.assertEqual(float(method.bias_[0]), 0.0)
        self.assertNotEqual(float(method.bias_[1]), 0.0)

    def test_step_schedules(self):
        for schedule, expected in (
            ("fixed", [0.8, 0.8, 0.8]),
            ("sqrt", [0.8, 0.8 / 2**0.5, 0.8 / 3**0.5]),
            ("harmonic", [0.8, 0.4, 0.8 / 3]),
        ):
            method = LogitBiasCalibrator(
                self.gen,
                n_cal=50,
                n_rounds=3,
                eta=0.8,
                step_schedule=schedule,
                space=self.gen.space,
            ).fit(self.target)
            etas = [row["eta"] for row in method.trace_]
            np.testing.assert_allclose(etas, expected)
        with self.assertRaises(ValueError):
            LogitBiasCalibrator(self.gen, step_schedule="bad", space=self.gen.space)
        with self.assertRaises(ValueError):
            LogitBiasCalibrator(self.gen, subfloor="bad", space=self.gen.space)

    def test_subfloor_modes_on_unresolvable_codes(self):
        # 40 rare codes with target 1e-3 each: below the floor 1/(2*100), but
        # their pooled mass (0.04) is measurable. The generator under-emits
        # them twofold.
        n_rare = 40
        base = np.concatenate([[0.0], np.full(n_rare, np.log(5e-4))])
        target = np.concatenate([[0.5], np.full(n_rare, 1e-3)])
        results = {}
        for mode in ("pooled", "freeze", "off"):
            gen = ToyGenerator(base, seed=1)
            method = LogitBiasCalibrator(
                gen, n_cal=100, n_rounds=4, subfloor=mode, seed=0, space=gen.space
            ).fit(dict(zip(gen.codes, target)))
            results[mode] = method
        pooled = results["pooled"]
        # One common bias for the whole band, pushing the under-emitted band up.
        self.assertAlmostEqual(float(np.ptp(pooled.bias_[1:])), 0.0, places=5)
        self.assertGreater(float(pooled.bias_[1]), 0.0)
        self.assertEqual(pooled.trace_[0]["band_size"], n_rare)
        # "off" floors every unresolved measurement above the target, which
        # suppresses the tail.
        self.assertTrue(np.all(results["off"].bias_[1:] < 0))
        self.assertIn("n_frozen", results["freeze"].trace_[0])

    def test_static_log_ratio_bias(self):
        gen = ToyGenerator(self.base, seed=3)
        method = StaticLogRatioBias(gen, n_cal=4000, clamp=4.0, space=gen.space)
        method.fit(self.target)
        np.testing.assert_allclose(
            method.bias_[:2],
            np.log(self.pi_star[:2]) - np.log(_sigmoid(self.base[:2])),
            atol=0.15,
        )
        self.assertEqual(float(method.bias_[4]), -4.0)
        self.assertEqual(method.report()["draws_consumed"], 4000)

    def test_cgm_calibrator_reduces_the_error(self):
        gen = ToyGenerator(self.base, seed=4)
        method = CGMCalibrator(
            gen, n_cal=2000, n_rounds=8, eta=5.0, seed=0, space=gen.space
        ).fit(self.target)
        self.assertEqual(len(method.trace_), 8)
        self.assertLess(method.trace_[-1]["l1"], method.trace_[0]["l1"])
        self.assertEqual(float(method.bias_[4]), -4.0)


class TestSelectionMethods(unittest.TestCase):
    """Importance resampling, rejection sampling and code thinning."""

    def setUp(self):
        # C0 over-emitted, C1 under-emitted, C2 never emitted but wanted.
        self.base = np.array([1.0, -2.0, -40.0])
        self.gen = ToyGenerator(self.base, seed=0)
        self.target = {"C0": 0.4, "C1": 0.3, "C2": 0.1}
        self.pi_star = np.array([0.4, 0.3, 0.1])

    def test_density_ratio_weights_single_code(self):
        # Pool prevalence 0.5, target 0.8: carriers get (0.8/0.5)/(0.2/0.5) = 4x.
        x = sp.csr_matrix(np.array([[1.0], [1.0], [0.0], [0.0]]))
        w, info = density_ratio_weights(x, np.array([0.8]))
        self.assertAlmostEqual(float(w.sum()), 1.0)
        self.assertAlmostEqual(float(w[0] / w[2]), 4.0)
        self.assertAlmostEqual(info["jaccard_weighted"], 1.0)
        self.assertEqual(info["n_zero_support"], 0)

    def test_density_ratio_weights_zero_target_kills_carriers(self):
        x = sp.csr_matrix(np.array([[1.0, 1.0], [0.0, 1.0]]))
        w, info = density_ratio_weights(x, np.array([0.0, 0.5]))
        self.assertEqual(float(w[0]), 0.0)
        self.assertEqual(info["n_zero_weight"], 1)
        with self.assertRaises(ValueError):
            density_ratio_weights(sp.csr_matrix(np.ones((2, 1))), np.array([0.0]))

    def test_incidence_matrix(self):
        x = incidence_matrix([{"visits": [["A"], ["A", "B"]]}], ["A", "B", "C"])
        self.assertEqual(x.toarray().tolist(), [[1.0, 1.0, 0.0]])

    def test_importance_resampler(self):
        method = ImportanceResampler(
            self.gen, pool_size=4000, seed=0, space=self.gen.space
        ).fit(self.target)
        out = method.generate(3000)
        self.assertEqual(len(out), 3000)
        self.assertEqual(out[7]["patient_id"], "synthetic_7")
        got = code_prevalence(out, self.gen.codes)
        # The two emitted codes move to their targets...
        np.testing.assert_allclose(got[:2], self.pi_star[:2], atol=0.04)
        # ...but the never-emitted code cannot be created by selection.
        self.assertEqual(got[2], 0.0)
        report = method.report()
        self.assertEqual(report["n_zero_support"], 1)
        self.assertAlmostEqual(report["unreachable_target_mass"], 0.1)
        self.assertEqual(report["draws_consumed"], 4000)
        self.assertLess(report["ess"], 4000)
        self.assertGreater(report["duplicate_fraction"], 0.0)
        self.assertLessEqual(report["unique_delivered"], 3000)

    def test_rejection_sampler(self):
        method = RejectionSampler(
            self.gen, pool_size=4000, seed=0, space=self.gen.space
        ).fit(self.target)
        out = method.generate(500)
        self.assertEqual(len(out), 500)
        got = code_prevalence(out, self.gen.codes)
        np.testing.assert_allclose(got[:2], self.pi_star[:2], atol=0.08)
        report = method.report()
        self.assertGreaterEqual(report["rejection_draws"], 500)
        self.assertAlmostEqual(
            report["acceptance_rate"], 500 / report["rejection_draws"]
        )

    def test_rejection_sampler_gives_up(self):
        method = RejectionSampler(
            self.gen, pool_size=50, max_passes=1, seed=0, space=self.gen.space
        ).fit(self.target)
        with self.assertRaises(RuntimeError):
            method.generate(10**6)

    def test_code_thinning_is_one_sided(self):
        method = CodeThinning(self.gen, n_cal=4000, seed=0, space=self.gen.space)
        method.fit(self.target)
        got = code_prevalence(method.generate(6000), self.gen.codes)
        # The over-emitted code is thinned down to its target...
        self.assertAlmostEqual(got[0], 0.4, delta=0.03)
        # ...the under-emitted code stays where the generator put it.
        self.assertAlmostEqual(got[1], float(_sigmoid(-2.0)), delta=0.03)
        self.assertEqual(float(method.keep_[1]), 1.0)
        report = method.report()
        self.assertEqual(report["n_codes_thinned"], 1)
        self.assertEqual(report["n_zero_support"], 1)
        self.assertGreater(report["deleted_fraction"], 0.0)

    def test_code_thinning_flat_records_and_zero_target(self):
        gen = ToyGenerator(np.array([2.0, 2.0]), seed=0, flat=True)
        method = CodeThinning(gen, n_cal=500, seed=0, space=gen.space)
        out = method.fit({"C0": 0.0, "C1": 1.0}).generate(200)
        self.assertTrue(all(isinstance(r["visits"], list) for r in out))
        got = code_prevalence(out, gen.codes)
        self.assertEqual(got[0], 0.0)
        self.assertGreater(got[1], 0.8)


class TestBuiltInGenerators(unittest.TestCase):
    """Emission spaces of the built-in generators, and one end-to-end run each
    for a token-stream generator and a multi-hot generator."""

    nested = [
        {"patient_id": "p0", "visits": [["A05B", "A05C"], ["A11D"], ["C129"]]},
        {"patient_id": "p1", "visits": [["A05B"], ["A04A", "B035"]]},
        {"patient_id": "p2", "visits": [["C129", "A11D"], ["A05C"], ["A04A"]]},
        {"patient_id": "p3", "visits": [["B035"], ["A05B", "C129"]]},
    ]
    codes = {"A05B", "A05C", "A11D", "C129", "A04A", "B035"}

    def _nested_dataset(self, name):
        return create_sample_dataset(
            samples=self.nested,
            input_schema={"visits": "nested_sequence"},
            output_schema={},
            dataset_name=name,
        )

    def _check_space(self, space, dim):
        self.assertEqual(set(space.code_list), self.codes)
        self.assertEqual(space.dim, dim)
        self.assertEqual(len(set(space.slots.tolist())), len(self.codes))
        self.assertLess(int(space.slots.max()), dim)

    def test_gpt2_end_to_end(self):
        model = GPT2(
            dataset=self._nested_dataset("prev_gpt2"),
            embed_dim=16,
            n_heads=2,
            n_layers=1,
            max_len=16,
            batch_size=2,
            epochs=1,
        )
        space = EmissionSpace.from_model(model)
        self._check_space(space, model.code_vocab_size + 3)
        method = LogitBiasCalibrator(model, n_cal=4, n_rounds=1, device="cpu")
        out = method.fit(self.nested).generate(3)
        self.assertEqual(len(out), 3)
        self.assertEqual(method.bias_.shape, (len(self.codes),))

    def test_promptehr_and_halo_spaces(self):
        prompt = PromptEHR(
            dataset=self._nested_dataset("prev_promptehr"),
            embed_dim=16,
            n_heads=2,
            n_layers=1,
            batch_size=2,
            epochs=1,
        )
        self._check_space(EmissionSpace.from_model(prompt), prompt.code_vocab_size + 5)
        halo = HALO(
            dataset=self._nested_dataset("prev_halo"),
            embed_dim=16,
            n_heads=2,
            n_layers=1,
            n_ctx=8,
            batch_size=2,
            epochs=1,
        )
        space = EmissionSpace.from_model(halo)
        self._check_space(space, halo.config.total_vocab_size)
        self.assertEqual(space.generate_kwargs, {"random_sampling": True})

    def test_medgan_end_to_end(self):
        flat = [
            {
                "patient_id": r["patient_id"],
                "visits": sorted({c for v in r["visits"] for c in v}),
            }
            for r in self.nested
        ]
        dataset = create_sample_dataset(
            samples=flat,
            input_schema={"visits": "multi_hot"},
            output_schema={},
            dataset_name="prev_medgan",
        )
        model = MedGAN(
            dataset=dataset,
            latent_dim=8,
            hidden_dim=8,
            discriminator_hidden_dim=8,
            batch_size=2,
            ae_epochs=1,
            gan_epochs=1,
        )
        space = EmissionSpace.from_model(model)
        self._check_space(space, model.input_dim)
        self.assertEqual(space.generate_kwargs, {"random_sampling": True})
        for cls in (LogitBiasCalibrator, CodeThinning):
            method = cls(model, n_cal=8, device="cpu").fit(flat)
            self.assertEqual(len(method.generate(4)), 4)

    def test_unknown_generator_needs_an_explicit_space(self):
        with self.assertRaises(TypeError):
            EmissionSpace.from_model(object())


if __name__ == "__main__":
    unittest.main()
