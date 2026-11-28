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
