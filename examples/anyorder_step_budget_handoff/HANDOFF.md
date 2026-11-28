# How Many Decoding Steps Do Diagnosis Codes Need? Summary, code and ML4H 2026 reviews

Written 2026-11-28. Submitted to ML4H 2026. A patient record here is a sequence of visits, and
a visit is a set of diagnosis codes. This note and the
paper sit in `examples/anyorder_step_budget_handoff/` on this branch.

## Code: PyHealth branch

The library code is this branch, [`anyorder-step-budget`](https://github.com/chufangao/PyHealth/tree/anyorder-step-budget), on top of upstream
`sunlabuiuc/PyHealth` master so it can be merged by pull request. No pull request is open
yet. The older paper-era scripts (`paper1/code`, `paper1/scripts`, `paper1/tools`), are in the
private repository `chufangao/synthetic_ehr` at commit `7e04294`. They default to the
abandoned direct reading; run them with `--protocol fitted` for the submitted numbers (see
Next steps, part d).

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

Summary of the submitted paper, `examples/anyorder_step_budget_handoff/paper/main.pdf`, built
from the LaTeX source beside it. The source and figures are the versions submitted to ML4H
2026; the build matches the submitted PDF on every page. The submitted version is the one to build on: a later draft that read budgets directly off the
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

## Next steps

The ML4H 2026 decision is not recorded. This list assumes a resubmission to CHIL 2027 (about
February 2027) or MLHC 2027 (about May 2027). "Fitted" is the submission's saturating-curve
reading of budgets; "direct" is the abandoned reading off the measured curve. Result files
named below are in `results/eval/paper1_iclr/` on the lab server, not in git.

**(a) Decisions for Andy**

- [ ] How to answer 645r's objection to fitted budgets above the visit length (K95 > m) in
  the main regression. The response promised to make the direct reading the primary
  protocol. That reading is abandoned, so the promise no longer holds. Options:
  - Keep the 28-band fit as the headline and move Table 9's spendable-band row into the main
    text: 24 bands, 0.99 m^0.55, clustered interval [0.31, 0.72], 3.87 steps at m = 11.82.
    Exists under fitted. 645r already said pre-specification is not a reason to keep the
    four bands with K95 > m in the headline.
  - Make that 24-band fit the headline. The printed rule changes from 1.38 m^0.43, and
    eICU's spendable-band interval reaches 1.21 (Table 4), so the paper loses "sublinear in
    every corpus".
  - Clamp each band's fitted budget at what the band can realise (largest realised step
    count, or largest visit length) and refit all 28 bands. Needs fitted re-read:
    `c17_feasible_refit.csv` holds direct readings only. Fitted band budgets and realised
    maxima are in `old_fitted/c8_band_refit_bands.csv`.
- [ ] Venue: CHIL 2027 or MLHC 2027.
- [ ] Which commitments in (b) to carry over. They were promised for the ML4H final version.
- [ ] Which experiments in (c) to run, if any. None is decided.

**(b) Changes the response committed to**

- [ ] Budgets against the held-out real split, per corpus and per band, and the rule refitted
  on held-out band budgets (645r, 3oUN, 4y3Q). Needs fitted re-read:
  `c18_holdout_corpus.csv`, `c18_holdout_bands.csv`, `c18_holdout_refit.csv` are direct.
  The real-against-held-out ceilings exist (no budget is read): `c18_holdout_ceiling.csv`.
- [ ] Spendable-band and clamped refits in Table 9 and Section 5.2 (645r). Follows (a).
  Spendable row exists under fitted (Table 9). Clamped rows need fitted re-read
  (`c17_feasible_refit.csv`).
- [ ] Replace "conditionally independent" for the one-step draw (645r) at `main.tex` lines
  362, 784 and 1297 with the response's wording: codes in a block "are drawn without
  replacement from a single un-updated distribution, so no code's draw conditions on the
  identity of other codes in the block." Text only.
- [ ] Rule in visit length and number of scored codes, K95 = 1.45 m^0.46 (V/200)^0.27, with
  the per-corpus table and the length-by-coverage interaction (3oUN, 4y3Q, NAaf). Needs
  fitted re-read: `c21_topk_mimic_iv_k95.csv`, `c21_topk_eicu_k95.csv`,
  `c22_vladder_*_k95.csv` and `c23_coverage_rule.json` are direct. MIMIC-III at 100, 200 and
  500 codes exists under fitted (`c12_topk_mimic_k95_fitted.csv`, already in the paper).
  One training seed per corpus.
- [ ] Per-corpus exponents at the 90, 95 and 99% targets (3oUN). Needs fitted re-read:
  `c19_percorpus_thresholds.csv` is direct. Fitted band budgets at all three targets are in
  `old_fitted/c7_threshold_refit_points.csv`.
- [ ] Scope text (645r, 3oUN, 4y3Q, NAaf): call K95 a "model-relative, metric-specific
  decoding budget" in the Abstract, Introduction and Section 4; add a short section on when
  four steps suffice and when they do not (rare codes, held-out likelihood, structure across
  visits); present the pooled rule as an empirical heuristic with a stated held-out error;
  name subgroup fidelity as future work. Text only. Quote the submission's heterogeneity
  cost (0.74 to 1.21 times), not the response's direct 0.81 to 1.13. The corpus jackknife
  in the response is direct (`c15_jackknife.json`) and needs a fitted re-read if kept.
- [ ] Presentation (NAaf, 4y3Q): move layer sizes, head counts and the auxiliary heads from
  Section 3 to the appendix; say how synthetic diagnosis records are used and how block
  decoding differs from one-shot and one-code-per-step generators; bring the HALO and
  latent-diffusion results forward; discuss claims data, ICD-10, and procedure and
  medication codes. Text only.
- [ ] Wall-clock and throughput table for every corpus and the HALO checkpoint, with a
  runtime column in Table 3 (4y3Q, NAaf). Exists (no budget is read): `c20_wallclock.csv`.
- [ ] Mortality result in Section 5.1 and Table 3, labelled a single-task sanity check
  (645r, NAaf). Exists (no budget is read): `c13_tstr_vs_k_mimic.json`.
- [ ] Four-step share at N, N/2 and N/4 patients (3oUN). Exists (no budget is read):
  `c16_cohort_size_mimic.json`.

**(c) Candidate experiments reviewers asked for (none committed)**

- [ ] An independent hospital system, ideally outside critical care (645r, 3oUN, 4y3Q).
- [ ] Block decoding on another generator architecture (4y3Q).
- [ ] Downstream tasks beyond mortality (645r, 3oUN, 4y3Q).
- [ ] Models larger than 11.7M parameters (3oUN).
- [ ] Fidelity by patient subgroup (3oUN).
- [ ] HALO block sweep with more than one generation seed per block size (3oUN).
- [ ] Privacy tests that do not sit at their floor (3oUN).
- [ ] Claims data, ICD-10, and procedure or medication codes (NAaf).

**(d) Code**

- [ ] The paper-era scripts at `7e04294` default to the direct reading. Every `--protocol`
  flag defaults to `direct`; pass `--protocol fitted` (`make_iclr_figs.k95_from_fit`) to
  get the submission's numbers. `response_analyses.py` (c17 to c20), `vocab_band_ladder.py`
  (c22), `coverage_rule.py` (c23) and `jackknife_corpora.py` (c15) have no flag and read
  direct only. Plain `*_k95.csv` files are direct; `*_k95_fitted.csv` and `old_fitted/`
  hold fitted readings. `c21_*.json` names the saturating fit as its estimator, but its
  `_k95.csv` values are direct.
- [ ] PyHealth port: MIMIC-III budget 3.20 against the paper's 3.74. The gap is unexplained.
  Known differences from the paper code: one training seed (paper: three); step grid 1, 2,
  4, 8, full (paper: 1 to 8, 16, 32, 39); plain AdamW without the one-cycle schedule or
  mixed precision; no Bernoulli one-step head or visit fields.
- [ ] Pull request to `sunlabuiuc/PyHealth`: not opened. Ask Andy before opening it.

## Data access

- MIMIC-III, MIMIC-IV and eICU are credentialed PhysioNet datasets. Each student needs their
  own PhysioNet credentialing (includes the CITI course) and a signed data use agreement
  for each of the three.
- The lab server holds the raw PhysioNet downloads, the prepared files, result files and
  checkpoints. Ask Andy for access once you are credentialed.
- Never commit or publicly share MIMIC or eICU data, prepared files, synthetic cohorts, or
  checkpoints trained on them. This branch is public.
- Synthea-COVID and MovieLens-25M are public downloads. The MovieLens corpus is built by
  `paper1/tools/make_e1_datasets.py --which movielens` at `7e04294`.
- Preparation scripts for MIMIC-IV, eICU and Synthea exist but are not in any git repository
  yet. No script exists for the prepared MIMIC-III file, `data/mimic/mimic.csv`.
- Train/test split, every corpus: sort the unique patient IDs as strings, then scikit-learn
  `train_test_split` with `random_state=42` and 1,000 test patients (`ehr_patient_split` in
  `src/run_benchmark.py` at `7e04294`). The test patients are the held-out reference and
  are never trained on.
