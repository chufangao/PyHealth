# How Many Decoding Steps Do Diagnosis Codes Need? Summary, code and ML4H 2026 reviews

Written 2026-11-28. Submitted to ML4H 2026. A patient record here is a sequence of visits, and
a visit is a set of diagnosis codes. This note and the
paper sit in `examples/anyorder_step_budget_handoff/` on this branch.

## Code: PyHealth branch

The library code is this branch, [`anyorder-step-budget`](https://github.com/chufangao/PyHealth/tree/anyorder-step-budget), on top of upstream
`sunlabuiuc/PyHealth` master so it can be merged by pull request. No pull request is open
yet. The older paper-era scripts (`paper1/code`, `paper1/scripts`, `paper1/tools`), which
produced the submitted results, are in the private repository
`chufangao/synthetic_ehr` at commit `7e04294`.

| | |
|---|---|
| Branch | [`anyorder-step-budget`](https://github.com/chufangao/PyHealth/tree/anyorder-step-budget) |
| Model code | `pyhealth/models/generators/anyorder.py`: `AnyOrderEHR`, with `generate(num_samples, steps=K)` |
| Methods | one model, decoded at any step count |
| Metrics | `pyhealth/metrics/generative/step_budget.py`: `visit_cooccurrence_score`, `read_step_budget` |
| Example | `examples/anyorder_step_budget_mimic3.py` |
| Tests | `tests/core/test_anyorder.py` (22) |
| Checked against the paper | MIMIC-III, one training seed: co-occurrence 0.451, 0.931, 0.947 at one, four and full steps; budget 3.20. The submission reports 0.546, 0.900, 0.918 and 3.74. The gap is unexplained. `read_step_budget` is the submission's saturating-curve reading and returns the same value as the paper's original function on identical inputs. |
| Not ported | age and categorical visit fields, Bernoulli one-step head, adaptive sampler, likelihood scoring |

```bash
git clone https://github.com/chufangao/PyHealth.git && cd PyHealth
git checkout anyorder-step-budget
pip install -e . && pytest tests/core/test_anyorder.py
```

The example runs on the MIMIC-III demo files bundled with PyHealth
(`test-resources/core/mimic3demo`), so no credentials are needed to try it. New experiments
should be built on this branch, with paper-only scripts kept on a separate
`anyorder-step-budget-paper` branch that is never sent upstream.

## Paper

Summary of the submitted paper (`examples/anyorder_step_budget_handoff/submitted_ml4h2026.pdf`).
Its LaTeX source is `examples/anyorder_step_budget_handoff/paper/main.tex`; the figure files
beside it were regenerated after submission, so the submitted PDF is the reference for
figures. `paper/main.pdf` is that source compiled on 2026-11-28 with those later figure files. The
submitted version is the one to build on: a later draft that read budgets directly off the
measured curve was abandoned. Reviews are in
`paper1/ml4h_reviews.md` of `chufangao/synthetic_ehr`.

**Question.** A generator emits a visit's codes over some number of decoding steps. Codes
committed in the same step cannot condition on each other, so committing too many at once
loses which diagnoses occur together. Published generators sit at the two extremes: all
codes at once (medGAN, EHRDiff) or one code per step (HALO, SynTEG). The paper measures the
space between.

**Model.** One network with an any-order code head trained by random masking, so it can
predict any subset of a visit's codes from the rest. One checkpoint therefore decodes a
visit of `m` codes in any number of blocks `K`, re-conditioning between blocks. `K = 1` is
one-shot and `K = m` is fully autoregressive. The model has 11.7M parameters.

**Measurement.**
- Co-occurrence score: for the 200 most frequent codes, the correlation between real and
  synthetic pairwise phi coefficients over visits. Phi removes each code's own rate.
- Step budget K95: the fewest steps that recover 95% of the gain from one step to one code
  per step. The submission reads it off a saturating curve fitted to the recovery curve.
- Corpora: MIMIC-III, MIMIC-IV, eICU, Synthea-COVID, and MovieLens-25M as a non-clinical
  control.

**Findings.**
1. Step budget. On MIMIC-III the co-occurrence score is 0.546 at one step, 0.900 at four
   and 0.918 fully sequential, while the per-code rate correlation stays near 0.99
   throughout. Budgets: Synthea 2.19, eICU 2.33, MIMIC-IV 3.09, MIMIC-III 3.74. MovieLens
   has no such knee (21.75). Twenty disease associations taken from the clinical literature
   saturate at the same step count (0.624, 0.913, 0.924 at one, four and full).
2. Sublinear scaling. Over 28 groups of visits by length, the budget follows
   K95 = 1.38 m^0.43, with a 95% interval on the exponent of [0.22, 0.61]. Per-corpus
   exponents differ (0.07 Synthea, 0.31 MIMIC-IV, 0.59 MIMIC-III, 0.59 eICU) and a common
   slope is rejected.
3. Transfer rule. Holding out one corpus at a time, the fitted rule has lower error than a
   best constant step count, always autoregressing, and a transferred confidence-adaptive
   sampler.
4. Other results. Model width barely moves the budget. Read off held-out likelihood, the
   budget is about twice as large. A train-on-synthetic mortality classifier reaches AUROC
   0.814, 0.828 and 0.829 at one, four and full steps, against 0.883 trained on real data.
   A published HALO checkpoint shows the same loss when too much is committed in parallel.

## Reviews (ratings 3, 4, 4, 4)

**645r, marginal reject, soundness 2, confidence 4**
- "About four steps" is narrower than it sounds: the budget is relative to the model's own
  ceiling and computed on the 200 commonest codes. From 100 to 500 codes the MIMIC-III
  budget goes from 2.82 to 5.59.
- The transfer rule rests on four corpora, two from one institution and one simulated, and
  a common slope is rejected. It is a heuristic, not a general property.
- Fitted budgets above the visit length (K95 > m) are kept in the main regression. These
  are artifacts of the curve fit and cannot be realised.
- Utility is one mortality task.
- Asks for: the scaling fit with K95 constrained to its feasible range and on spendable
  bands only; budgets recomputed against held-out real data; a correction of
  "conditionally independent" for the one-step draw; an independent hospital system
  outside critical care.

**3oUN, marginal accept, confidence 3**
- 16 of 28 bands come from MIMIC; eICU is the only independent held-out corpus.
- The exponent ranges from 0.32 to 0.69 across recovery targets and 0.07 to 0.59 across
  corpora.
- Only the 200 commonest codes; rarer bands need 5.5 to 14.6 steps, and the tail is where
  synthetic EHR is most used.
- Small models; the score has not converged in cohort size.
- One utility task, privacy metrics at their floor, no subgroup analysis.
- The efficiency gain is shown only on HALO, with one generation seed.
- Asks for: more EHR sources; a rule in both visit length and number of scored codes.

**4y3Q, marginal accept, confidence 3**
- K95 depends on the model, metric and target, so it is not a universal requirement.
- The four-step result covers common codes and within-visit structure only.
- The transfer rule is tested on few datasets, two from one institution.
- One architecture and one downstream task.
- Asks for: K95 described as a model-relative, metric-specific budget; the budget when rare
  codes matter; more institutions and architectures; absolute generation time and
  throughput.

**NAaf, marginal accept, presentation 2, confidence 3**
- The methods section is too detailed; move layer sizes and prediction heads to the
  appendix.
- Explain how synthetic diagnosis records are used and how this differs from existing
  methods.
- Bring runtime and the mortality experiment into the main text.
- Say when four steps suffice in practice and when they do not.
- Asks whether the findings apply to claims data, ICD-10, and procedure or medication
  codes.

The author response is in `paper1/response_ml4h_reviews.md` of
`chufangao/synthetic_ehr`.
