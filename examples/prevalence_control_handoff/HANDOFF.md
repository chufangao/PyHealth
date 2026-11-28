# Training-Free Rare-Code Calibration for Synthetic EHR Generators: summary, code and ML4H 2026 reviews

Written 2026-11-28. Submitted to ML4H 2026. A patient record here is a sequence of visits, and
a visit is a set of diagnosis codes. This note and the
paper sit in `examples/prevalence_control_handoff/` on this branch.

## Code: PyHealth branch

The library code is this branch, [`prevalence-control`](https://github.com/chufangao/PyHealth/tree/prevalence-control), on top of upstream
`sunlabuiuc/PyHealth` master so it can be merged by pull request. No pull request is open
yet. The older paper-era scripts (`paper2/code`), which
produced the submitted results, are in the private repository
`chufangao/synthetic_ehr` at commit `7e04294`.

| | |
|---|---|
| Branch | [`prevalence-control`](https://github.com/chufangao/PyHealth/tree/prevalence-control) |
| Model code | `logit_bias` argument on `generate()` of HALO, GPT2, PromptEHR, MedGAN, CorGAN; `pyhealth/models/generators/prevalence/` |
| Methods | `LogitBiasCalibrator` (the paper's method) and baselines: `ReferenceDecoding`, `StaticLogRatioBias`, `CGMCalibrator`, `ImportanceResampler`, `RejectionSampler`, `CodeThinning` |
| Metrics | `pyhealth/metrics/generative/fidelity.py`: prevalence Jaccard, tail mass, co-occurrence, record shape |
| Example | `examples/prevalence_control_mimic3_gpt2.py` |
| Tests | `tests/core/test_prevalence_control.py` (26), `tests/core/test_generative_fidelity.py` (6) |
| Checked against the paper | Matches `paper2/code` on identical toy inputs to within 2e-6. No stored paper result has been reproduced on a real checkpoint yet. |
| Not ported | benchmark driver, table and figure scripts |

```bash
git clone https://github.com/chufangao/PyHealth.git && cd PyHealth
git checkout prevalence-control
pip install -e . && pytest tests/core/test_prevalence_control.py tests/core/test_generative_fidelity.py
```

The example runs on the MIMIC-III demo files bundled with PyHealth
(`test-resources/core/mimic3demo`), so no credentials are needed to try it. New experiments
should be built on this branch, with paper-only scripts kept on a separate
`prevalence-control-paper` branch that is never sent upstream.

## Paper

Summary from `examples/prevalence_control_handoff/paper/main.tex`. The compiled paper is
`examples/prevalence_control_handoff/paper/main.pdf` (built 2026-11-28). Reviews are in `paper2/ml4h_reviews.txt` of `chufangao/synthetic_ehr`.

**Problem.** Five generators (MedGAN, CorGAN, GPT-2, PromptEHR, HALO) on MIMIC-III,
MIMIC-IV and eICU all get the frequencies of rare diagnosis codes wrong, even when
aggregate prevalence metrics look good. The errors arise at the decoder: top-k and top-p
sampling deletes rare codes the model has learned, thresholding in the GANs removes the
tail, one saturated GAN inflates it, and per-code sigmoid decoding errs in both directions.

**Method.** Add one bias per code to the decoder logits and tune it after training with a
five-round loop: generate a small batch, count each code, and move the bias by the log
ratio of training frequency to generated frequency. There are no gradients, no retraining
and no auxiliary network.

**Claim.** For every generator whose decoder is not saturated, the loop restores rare-code
mass while leaving joint realism, privacy and downstream utility intact or improved.

## Reviews (ratings 1, 3, 4, 4)

**fkTd, strong reject, soundness 1, confidence 4**
- No distribution-free baseline. Rejection sampling or importance resampling might work as
  well; wants a cost comparison.
- Realism is not established ("This point MUST be addressed"). The bias may damage
  realism and selection might preserve it better; fixing the appearance rate alone can be
  gamed. Wants co-occurrence analysis.
- The LSTM discriminator shows near-perfect separation everywhere, so it proves nothing.
- Minor: try fine-tuning GPT-2; sweep sampling settings (top-k and top-p off) and state the
  values used; say how the generators were trained; describe the discriminator pipeline and
  report balanced accuracy and F1.

**Pyks, marginal reject, confidence 3**
- Related work and baselines omit methods built for rare events: RareSyn (Wang et al.
  2025, knowledge graph) and Lin et al. 2025 (reinforcement learning). Justify calibration
  over train-time methods.
- All three datasets are intensive care. Discuss other settings such as MOVER
  (post-operative) and All of Us (longitudinal).
- Figure 2 has unlabelled ticks and unnecessary italic notes.

**7L3i, marginal accept, confidence 4**
- Only marginal prevalence is calibrated; nothing shows rare codes land in the right
  patients. Wants co-occurrence or conditional prevalence.
- The abstract overclaims: some privacy and realism metrics get slightly worse and the
  deepest tail stays incomplete.
- For CorGAN the calibrated setting also switches thresholding to Bernoulli sampling.
  Wants a Bernoulli-only baseline.
- One training run per generator, so the uncertainty misses training variability.

**2pSG, marginal accept, confidence 4**
- Mainly marginal calibration; higher-order structure, temporal dynamics and rare
  co-occurrence are not established.
- Failure cases: saturated MedGAN, and an incomplete deepest tail for some models.
- Diagnosis codes only; wants medications, procedures or labs.
- Privacy evaluation gives no formal guarantee.
- Asks about: sensitivity to batch size, number of rounds and clamp; co-occurrence and
  temporal fidelity after calibration; transfer to other code types; how to trade tail mass
  against head correlation.

The author response is in `paper2/response_ml4h_reviews.md` of
`chufangao/synthetic_ehr`.

## Next steps

Status below is checked against `paper/main.tex`, which was last edited 2026-10-12, after
submission. No copy of the submitted PDF exists, so it may differ from what reviewers read.
"Response" means `paper2/response_ml4h_reviews.md` (coverage audit in Section 1,
commitments in Section 8). Result files are under `paper2/results/analysis/` unless a path
is given; `paper2/results/` is not in git (see Data access).

**Decided (2026-11-28)**
- Resubmit to CHIL 2027 (deadline about February 2027).
- No fine-tuning baseline. The response promised a DPO/RL baseline on GPT-2 (fkTd, Pyks);
  it is dropped. Answer both reviewers in Related Work and Discussion instead (see the
  RareSyn and Lin et al. item in (b)).

**(a) Decisions for Andy**
- [ ] Which candidate experiments in (c) to run, if any.
- [ ] Code link. `main.tex` links an anonymous mirror; this branch is public and not
  anonymous.

**(b) Changes the response committed to** (fkTd first)
- [ ] Importance resampling and rejection sampling, built as fkTd described them, on all 15
  cells with 3 seeds, plus a cost table and figure (fkTd). **Results exist, not written:**
  `response_<ds>.csv` rows `imp_p*` and `rej_p*`; ESS, duplicates and draws in each cell's
  `resample_meta.json`, wall-clock in `status.json`. The response reports prevalence
  Jaccard, which `main.tex` never defines.
- [ ] Balanced discriminator (1:1 real to synthetic; balanced accuracy, AUROC, F1; logistic
  regression and random forest checks) in Section 3.2 and every table, saying the old LSTM
  accuracy was class-imbalanced (fkTd, 7L3i). **Results exist, not written:**
  `paper2/results/eval/disc_metrics_<ds>.csv`, `disc_*` columns of `response_<ds>.csv`.
- [ ] Co-occurrence: phi correlation (top 200 codes), comorbidity log-odds MAE and
  P(b | a) MAE (top 40), with the three cells that get worse (fkTd, 7L3i, 2pSG).
  **Results exist, not written:** `joint_<ds>.csv`. Failure case (iv) in Section 6 says
  calibration leaves co-occurrence unchanged; these results do not support that.
- [ ] Rare-code check: P(c_head | c_rare) against the full training cohort (fkTd, 7L3i,
  2pSG). **Not run.**
- [ ] State the reference decoding settings (GPT-2 and PromptEHR top_k=50, top_p=0.95,
  T=1.0; HALO Bernoulli at T=1.0; GANs threshold 0.5) and add the sampling sweep (36 GPT-2
  cells per MIMIC dataset, 8 PromptEHR) to the main text and appendix (fkTd). **Results
  exist, not written:** `vanilla_sweep_*` and `calib_sweep_*` rows of `response_mimic.csv`
  and `response_mimic_iv.csv`.
- [ ] Generator training table: architecture, optimizer, epochs, wall-clock (fkTd).
  **Results exist, not written:** `paper2/results/<model>/<ds>/ckpt/train_meta.json`
  (times, sizes, parameter counts); architecture and optimizer only in response Section 4.3.
  The appendix Compute paragraph disagrees with these files (PromptEHR "roughly 24 h"
  against 1.2 to 5.4 h).
- [ ] Utility as train-on-synthetic mortality AUROC from a bag-of-codes logistic regression
  (fkTd, 7L3i). **Results exist, not written:** `tstr_lr_auroc.csv`. The current "ML
  utility" column is an accuracy gap (`tstr_gap_acc`); the text calls it an AUROC gap.
- [ ] Related work and Discussion on RareSyn and Lin et al. 2025, and why calibration over
  train-time methods, without a fine-tuning baseline: training-free, corrects over- and
  under-emission, works on every decoder family (response Section 5.1) (Pyks, fkTd).
  **Text not written;** neither is in `references.bib`.
- [ ] Discussion of settings outside intensive care, citing MOVER and All of Us (Pyks).
  **Text not written.**
- [ ] Figure 2: remove the italic notes under the model names and label the ticks (Pyks).
  The response says this was done; `paper/figures/fig_mass.pdf` still shows the notes.
  **Not done.**
- [ ] Narrow "intact or improved" in the abstract, Contribution 1 and Results; name the
  incomplete deepest tail and the NNAAR increases for GPT-2 and HALO on MIMIC-IV (7L3i).
  **Text not written.**
- [ ] Bernoulli-only GAN rows (bias 0, Bernoulli sampling in place of the 0.5 threshold) in
  all main tables, crediting CorGAN's tail recovery to the sampler switch (7L3i). **Results
  exist, not written:** `vanilla_bern` rows of `response_<ds>.csv`, `tail_mass_<ds>.csv`,
  `joint_<ds>.csv`, `tstr_lr_auroc.csv`.
- [ ] 3 training seeds, each with 3 calibration seeds, for MedGAN, CorGAN and GPT-2 on
  MIMIC-III and eICU (7L3i). **Not run;** every cell has one checkpoint.
- [ ] Visits per patient and codes per visit in Results and Limitations (2pSG). **Results
  exist, not written:** numbers only in response Section 7.1; no script or file was kept.
  `compute_record_shape` in `fidelity.py` computes both.
- [ ] Failure cases: saturated MedGAN read from the bias trace, and truncation removal plus
  calibration as the main-text recipe (2pSG). **Partly in main.tex:** the failure-case
  paragraph exists; the combined runs are only in the appendix sweep table.
- [ ] Sensitivity to n_cal, K and C summarized in Section 5 (2pSG). **Partly in main.tex:**
  Section 5 covers rounds; batch size and clamp are only in the appendix.
- [ ] (epsilon, 0)-DP version: Laplace noise on the target prevalence once before the loop,
  in Sections 5 and 7 (2pSG). **Text not written.**
- [ ] Tail-only masked calibration ablation (2pSG). **Not run.**
- [ ] Diagnoses plus ICD procedure codes on MIMIC-III, appendix (2pSG). **Not run.**
- [ ] Not raised by reviewers: Section 3.2 and the MIMIC-IV table caption say ICD-10;
  `prepare_mimic_iv.py` keeps only `icd_version == 9` codes.

**(c) Candidate experiments reviewers asked for, not committed** (none decided)
- [ ] RareSyn as a baseline, beyond related work (Pyks).
- [ ] A cohort outside intensive care, such as MOVER or All of Us (Pyks).
- [ ] Training-seed variation for HALO and PromptEHR, and on MIMIC-IV (7L3i).
- [ ] A check that the small privacy and realism losses are within seed variation, the
  alternative 7L3i gave to rewording the abstract (7L3i).
- [ ] Medications or laboratory events, beyond procedure codes (2pSG).
- [ ] Temporal dynamics beyond visit counts, and structure beyond code pairs (2pSG).
- [ ] Privacy beyond the two distance-based attacks, or a run with the noised target (2pSG).

**(d) Code**
- [ ] No stored paper result has been reproduced through this branch's API on a real
  checkpoint. Start with GPT-2 on MIMIC-III: checkpoint `paper2/results/gpt2/mimic/ckpt/`,
  compare with `paper2/results/gpt2/mimic/calib__s0/` (`bias.json`, `calib_trace.json`,
  `synth.csv`) and its row in `response_mimic_cells.csv`. Use the paper's prepared file and
  split; the example builds its own cohort with `MIMIC3Dataset` and `split_by_patient`. The
  checkpoint was trained with the patched PyHealth in `paper2/code/pyhealth_patches/`;
  loading it on this branch is untested.
- [ ] Port the benchmark driver and table and figure scripts from `paper2/code` at
  `7e04294` to `prevalence-control-paper`: `run_ml4h_bench.py`, `make_tables.py`,
  `make_supp.py`, `make_figs.py`, and for the response `resample_baseline.py` (plain
  weights only), `disc_rerun.py`, `joint_metrics.py`, `tail_mass.py`, `tstr_lr.py`,
  `response_summary.py`, `make_response_table.py`. None is ported.
- [ ] Pull request to `sunlabuiuc/PyHealth`: not opened. Ask Andy before opening it.

## Data access

- Each student needs their own PhysioNet credentialing (including the CITI course) and a
  signed data use agreement for MIMIC-III, MIMIC-IV and eICU. Credentials are personal.
- The lab server holds the raw PhysioNet downloads, the prepared files, the generator
  checkpoints and `paper2/results/`. Ask Andy for access once credentialed.
- Never commit or publicly share MIMIC or eICU data, prepared files, patient ID lists,
  synthetic cohorts (`synth.csv`) or checkpoints trained on them. This branch is public.
- Prepared files sit in the private repository's `data/` folder on the server, not in git:
  `data/mimic/mimic.csv`, `data/mimic_iv/mimic_iv.csv`, `data/eicu/eicu.csv`, each with
  frozen `train_patient_ids.txt` and `test_patient_ids.txt`. `data/prepare_mimic_iv.py`
  (MIMIC-IV v2.0) and `data/prepare_eicu.py` (eICU-CRD v2.0) exist there and are in no git
  repository. No script exists for `data/mimic/mimic.csv`.
- Split: patient-level, sorted unique patient IDs, scikit-learn `train_test_split` with
  seed 42, 1,000 held-out test patients per dataset. Training splits are 35,653
  (MIMIC-III), 130,136 (MIMIC-IV) and 117,728 (eICU) patients; each generator fits on 95%
  and validates on 5%. The loader checks the split against the frozen ID lists.
