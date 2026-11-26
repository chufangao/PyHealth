pyhealth.models.AnyOrderEHR
===================================

AnyOrderEHR: a synthetic-EHR generator whose number of decoding steps per
visit is chosen at sampling time. Bag-of-codes generators commit every code of
a visit in one step and autoregressive generators commit one code per step;
AnyOrderEHR trains one any-order code head by random masking, so a single
checkpoint can emit a visit in any number of blocks between those two
extremes. Sweeping ``generate(..., steps=K)`` on one checkpoint measures how
many steps a corpus needs before its within-visit co-occurrence structure is
recovered; see :func:`pyhealth.metrics.generative.read_step_budget`.

Reference:
    Gao, C. et al. *How Many Decoding Steps Do Diagnosis Codes Need?*

.. autoclass:: pyhealth.models.AnyOrderEHR
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.generators.anyorder.block_sizes

.. autofunction:: pyhealth.models.generators.anyorder.gumbel_top_b
