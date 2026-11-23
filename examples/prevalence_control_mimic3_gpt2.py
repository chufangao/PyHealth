"""Example: prevalence control for a synthetic-EHR generator on MIMIC-III.

Author: Chufan Gao
Paper: Training-free prevalence calibration for synthetic-EHR generators.

A trained generator rarely reproduces how often each diagnosis code occurs in
its training data. GPT2 samples with top-k/top-p truncation, so rare codes are
cut off and under-emitted. This example trains GPT2 once and then compares
every method in ``pyhealth.models.generators.prevalence`` on the same
checkpoint, without retraining:

    ReferenceDecoding     the generator as trained
    LogitBiasCalibrator   closed-loop per-code logit bias (the proposed method)
    StaticLogRatioBias    one-shot log(target / measured) bias
    CGMCalibrator         closed loop with a squared-error update
    ImportanceResampler   importance resampling from a reference pool
    RejectionSampler      rejection sampling with the same weights
    CodeThinning          deletion of over-emitted codes

Each method is scored with the fidelity metrics: prevalence Jaccard (marginals),
tail mass of the rarer half of the vocabulary (1.0 is calibrated), phi
agreement (code-pair dependence), and the share of delivered records that are
distinct.

What to look for on the full cohort: the calibrator moves the marginals and
restores tail mass while keeping the pair structure; the selection baselines
cannot deliver a code the pool never emitted and return mostly duplicates;
thinning can only lower prevalence.

Swap GPT2 for PromptEHR, HALO (with EHRGenerationMIMIC3), or MedGAN/CorGAN
(with EHRCodeSetGenerationMIMIC3) and the comparison is unchanged.

Data: MIMIC-III v1.4 (https://physionet.org/content/mimiciii/1.4/,
credentialed); only DIAGNOSES_ICD (plus the core PATIENTS/ADMISSIONS tables)
is read. Set ``MIMIC3_ROOT`` below. To try it without credentials, set
``MIMIC3_ROOT`` to ``test-resources/core/mimic3demo`` in this repository (a
handful of patients: it only checks that the pipeline runs).

Run: ``python examples/prevalence_control_mimic3_gpt2.py``. With ``dev=True``
it takes a few minutes on a laptop CPU; a GPU helps on the full cohort.
"""

from pyhealth.datasets import MIMIC3Dataset, split_by_patient
from pyhealth.metrics.generative import compute_fidelity_metrics
from pyhealth.models import GPT2
from pyhealth.models.generators.prevalence import (
    CGMCalibrator,
    CodeThinning,
    ImportanceResampler,
    LogitBiasCalibrator,
    ReferenceDecoding,
    RejectionSampler,
    StaticLogRatioBias,
)
from pyhealth.tasks import EHRSequenceGenerationMIMIC3, to_evaluation_dataframe

# Folder with the MIMIC-III CSV(.gz) files.
MIMIC3_ROOT = "/path/to/mimic-iii-clinical-database-1.4"

# Small settings for the dev subset. On the full cohort the paper uses
# N_CAL = 2000, N_GEN = 6000 and POOL_SIZE = 30000.
N_CAL = 200
N_GEN = 300
POOL_SIZE = 1000
SEED = 0


if __name__ == "__main__":
    # STEP 1: Load MIMIC-III and apply the sequence-encoded generation task.
    base_dataset = MIMIC3Dataset(
        root=MIMIC3_ROOT,
        tables=["diagnoses_icd"],
        dev=True,
    )
    sample_dataset = base_dataset.set_task(EHRSequenceGenerationMIMIC3())
    train_dataset, val_dataset, test_dataset = split_by_patient(
        sample_dataset, [0.8, 0.1, 0.1]
    )

    # STEP 2: Train the generator once. Every method below reuses it as is.
    model = GPT2(
        dataset=sample_dataset,
        embed_dim=128,
        n_heads=4,
        n_layers=4,
        max_len=256,
        batch_size=16,
        epochs=5,
        lr=1e-4,
        save_dir="./gpt2_save",
    )
    model.train_model(train_dataset, val_dataset=val_dataset)

    # STEP 3: Real records. The training records define the target prevalence;
    # the held-out test records are what the delivered cohorts are scored on.
    processor = sample_dataset.input_processors["visits"]
    index_to_code = {idx: code for code, idx in processor.code_vocab.items()}

    def to_records(subset):
        records = []
        for item in subset:
            visits = []
            for row in item["visits"]:
                codes = [
                    index_to_code[idx]
                    for idx in processor.visit_code_ids(row)
                    if index_to_code.get(idx) not in (None, "<pad>", "<unk>")
                ]
                if codes:
                    visits.append(codes)
            records.append({"visits": visits})
        return records

    train_records = to_records(train_dataset)
    test_records = to_records(test_dataset)
    schema = {"visit_codes": str, "labels": int, "time": int, "id": str}
    test_df = to_evaluation_dataframe(test_records).astype(schema)

    # STEP 4: The methods. All share fit(target) / generate(n) / report().
    methods = {
        "reference": ReferenceDecoding(model),
        "calibrated (ours)": LogitBiasCalibrator(
            model, n_cal=N_CAL, n_rounds=5, seed=SEED
        ),
        "static log-ratio": StaticLogRatioBias(model, n_cal=N_CAL, seed=SEED),
        "CGM update": CGMCalibrator(model, n_cal=N_CAL, n_rounds=12, seed=SEED),
        "importance resampling": ImportanceResampler(
            model, pool_size=POOL_SIZE, seed=SEED
        ),
        "rejection sampling": RejectionSampler(model, pool_size=POOL_SIZE, seed=SEED),
        "code thinning": CodeThinning(model, n_cal=N_CAL, seed=SEED),
    }

    # STEP 5: Fit each method to the training prevalence, deliver N_GEN
    # patients, and score them against the held-out patients.
    rows = []
    for name, method in methods.items():
        print(f"\n=== {name} ===")
        try:
            synthetic = method.fit(train_records).generate(N_GEN)
        except (RuntimeError, ValueError) as err:
            # Selection can fail outright: every pool record may get zero
            # weight, or rejection sampling may never accept enough records.
            print(f"  failed: {err}")
            continue
        syn_df = to_evaluation_dataframe(synthetic).astype(schema)
        scores = compute_fidelity_metrics(test_df, syn_df)
        report = method.report()
        distinct = len({str(p["visits"]) for p in synthetic}) / max(len(synthetic), 1)
        rows.append(
            (
                name,
                scores["Prevalence_Jaccard"],
                scores["MassRatio_bot50"],
                scores["Phi_Pearson"],
                distinct,
                report.get("rejection_draws", report["draws_consumed"]),
            )
        )

    # STEP 6: One comparison table.
    header = (
        f"{'method':24s} {'prev. Jaccard':>13s} {'tail mass':>10s} "
        f"{'phi Pearson':>12s} {'distinct':>9s} {'draws':>9s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for name, jaccard, tail, phi, distinct, draws in rows:
        print(
            f"{name:24s} {jaccard:13.3f} {tail:10.3f} {phi:12.3f} "
            f"{distinct:9.3f} {draws:9d}"
        )
