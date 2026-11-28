"""Example: how many decoding steps do diagnosis codes need? (MIMIC-III)

Author: Chufan Gao
Paper: How Many Decoding Steps Do Diagnosis Codes Need?

Generators of diagnosis-code records differ in how many codes of a visit they
commit per sampling step. Bag-of-codes models commit all of them at once;
autoregressive models commit one at a time. Codes committed together cannot
depend on each other, so fewer steps is faster but loses which diagnoses occur
together.

AnyOrderEHR turns the step count into a decode-time setting: one trained
checkpoint can emit a visit in any number of steps. This example

1. trains AnyOrderEHR once on MIMIC-III diagnosis codes,
2. generates a cohort at 1, 2, 4, 8 steps per visit and at one code per step,
3. scores each cohort's within-visit co-occurrence against the real data
   (with per-code rates controlled for) and times the generation, and
4. reads off the step budget from a saturating curve fitted to those scores:
   the smallest step count that recovers 95% of the gap between one step and
   full sequential decoding.

What to look for on the full cohort: the per-code prevalence correlation is
already high at one step, while the co-occurrence score starts low and
saturates after a few steps, well before one code per step.

The budget is relative to this checkpoint's own one-step and full-sequence
scores, and specific to this score, the scored codes (TOP_K) and the cohort
size. It says how many steps the model needs to reach its own ceiling.

Data: MIMIC-III v1.4 (https://physionet.org/content/mimiciii/1.4/,
credentialed); only DIAGNOSES_ICD (plus the core PATIENTS/ADMISSIONS tables)
is read. Set ``MIMIC3_ROOT`` below. To try it without credentials, set
``MIMIC3_ROOT`` to ``test-resources/core/mimic3demo`` in this repository (a
handful of patients: it only checks that the pipeline runs).

Run: ``python examples/anyorder_step_budget_mimic3.py``. With ``dev=True`` it
takes a few minutes on a laptop CPU; a GPU helps on the full cohort.
"""

import time

import numpy as np

from pyhealth.datasets import MIMIC3Dataset, split_by_patient
from pyhealth.metrics.generative import (
    compute_prevalence_metrics,
    read_step_budget,
    visit_cooccurrence_score,
)
from pyhealth.models import AnyOrderEHR
from pyhealth.tasks import EHRSequenceGenerationMIMIC3, to_evaluation_dataframe

# Folder with the MIMIC-III CSV(.gz) files.
MIMIC3_ROOT = "/path/to/mimic-iii-clinical-database-1.4"

# Steps per visit to compare; None is one code per step (full sequential).
STEP_GRID = [1, 2, 4, 8, None]
# Generation seeds averaged per grid point.
SEEDS = [0, 1, 2]
# Most frequent codes scored. Rarer codes need more steps: widen to see it.
TOP_K = 200
TARGET = 0.95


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

    # STEP 2: Train once. Every step count below decodes this one checkpoint.
    # Small config for the dev subset; the paper uses embed_dim=256,
    # n_layers=4 and max_codes=39 on the full cohort.
    model = AnyOrderEHR(
        dataset=sample_dataset,
        embed_dim=128,
        n_heads=4,
        n_layers=2,
        head_layers=2,
        max_visits=32,
        max_codes=39,
        batch_size=32,
        epochs=10,
        lr=3e-4,
        save_dir="./anyorder_save",
    )
    model.train_model(train_dataset, val_dataset=val_dataset)

    # STEP 3: Real training records as the reference cohort.
    processor = sample_dataset.input_processors["visits"]
    index_to_code = {idx: code for code, idx in processor.code_vocab.items()}

    def to_records(subset):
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
            yield {"visits": visits}

    schema = {"visit_codes": str, "labels": int, "time": int, "id": str}
    train_df = to_evaluation_dataframe(to_records(train_dataset)).astype(schema)
    n_gen = len(train_dataset)  # compare cohorts of the reference's size

    # STEP 4: Decode the same checkpoint at every step count.
    rows = []
    for steps in STEP_GRID:
        scores, prevalence, seconds = [], [], []
        for seed in SEEDS:
            start = time.time()
            synthetic = model.generate(n_gen, steps=steps, seed=seed)
            seconds.append(time.time() - start)
            syn_df = to_evaluation_dataframe(synthetic).astype(schema)
            scores.append(visit_cooccurrence_score(train_df, syn_df, top_k=TOP_K))
            prevalence.append(
                compute_prevalence_metrics(train_df, syn_df)["Prevalence_Pearson"][0]
            )
        rows.append(
            {
                "steps": steps,
                "calls": model.generation_stats_["mean_steps"],
                "cooccurrence": float(np.nanmean(scores)),
                "prevalence": float(np.mean(prevalence)),
                "seconds": float(np.mean(seconds)),
            }
        )

    # STEP 5: The recovery curve and the budget. The last grid point stands
    # for one code per step, so it sits at the largest visit length.
    grid = [s if s is not None else model.max_codes for s in STEP_GRID]
    budget = read_step_budget(grid, [r["cooccurrence"] for r in rows], target=TARGET)
    recovery = budget["recovery"] or [float("nan")] * len(rows)

    header = (
        f"{'steps':>6s} {'head calls':>11s} {'co-occurrence':>14s} "
        f"{'recovered':>10s} {'prevalence':>11s} {'seconds':>8s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for row, share in zip(rows, recovery):
        label = "full" if row["steps"] is None else str(row["steps"])
        print(
            f"{label:>6s} {row['calls']:11.2f} {row['cooccurrence']:14.3f} "
            f"{share:10.2f} {row['prevalence']:11.3f} {row['seconds']:8.1f}"
        )
    print(
        f"\nStep budget at {TARGET:.0%} recovery, {TOP_K} most frequent codes: "
        f"{budget['budget']:.2f} steps per visit ({budget['form']} curve)"
    )
