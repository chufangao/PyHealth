pyhealth.models.generators.prevalence
=====================================

Prevalence control for synthetic-EHR generators. A fitted generator rarely
reproduces the per-code patient-level prevalence of its training data: rare
codes are under-emitted by truncated softmax decoders, over-emitted by
per-code sigmoid decoders, and removed altogether by threshold decoding. The
methods below take a fitted generator and a target prevalence and deliver
synthetic patients whose prevalence is closer to that target, without
retraining. They share one interface, so the proposed calibration and its
baselines can be swapped on any generator:

.. code-block:: python

    from pyhealth.models.generators.prevalence import LogitBiasCalibrator

    method = LogitBiasCalibrator(model, n_cal=2000, n_rounds=5)
    method.fit(train_records)           # real records, or {code: prevalence}
    synthetic = method.generate(6000)   # same record shape as model.generate
    method.report()                     # draws consumed and diagnostics

The bias-based methods use the ``logit_bias`` argument of ``generate``, which
:class:`~pyhealth.models.HALO`, :class:`~pyhealth.models.GPT2`,
:class:`~pyhealth.models.PromptEHR`, :class:`~pyhealth.models.MedGAN` and
:class:`~pyhealth.models.CorGAN` accept. Decoding settings (top-k, top-p,
Bernoulli versus threshold decoding) are passed through ``generate_kwargs``.

Interface
-------------------------------------

.. autoclass:: pyhealth.models.generators.prevalence.PrevalenceMethod
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.generators.prevalence.EmissionSpace
    :members:
    :undoc-members:
    :show-inheritance:

Calibrated logit bias
-------------------------------------

.. autoclass:: pyhealth.models.generators.prevalence.LogitBiasCalibrator
    :members:
    :undoc-members:
    :show-inheritance:

Baselines
-------------------------------------

.. autoclass:: pyhealth.models.generators.prevalence.ReferenceDecoding
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.generators.prevalence.StaticLogRatioBias
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.generators.prevalence.CGMCalibrator
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.generators.prevalence.ImportanceResampler
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.generators.prevalence.RejectionSampler
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.generators.prevalence.CodeThinning
    :members:
    :show-inheritance:

Helpers
-------------------------------------

.. autofunction:: pyhealth.models.generators.prevalence.code_prevalence

.. autofunction:: pyhealth.models.generators.prevalence.prevalence_jaccard

.. autofunction:: pyhealth.models.generators.prevalence.density_ratio_weights
