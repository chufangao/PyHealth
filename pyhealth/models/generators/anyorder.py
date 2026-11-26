"""AnyOrderEHR: one checkpoint, any number of decoding steps per visit.

Author: Chufan Gao
Paper: How Many Decoding Steps Do Diagnosis Codes Need?

Synthetic-EHR generators fix by architecture how many codes of a visit are
committed per sampling step: bag-of-codes models (MedGAN, CorGAN) commit all of
them at once, autoregressive models (HALO, GPT2, PromptEHR) one at a time.
Codes committed in the same step cannot condition on each other, so the first
family is fast but loses which codes occur together, and the second keeps that
structure at one network call per code.

AnyOrderEHR makes the number of steps a decode-time setting. Its code head is
trained with random masking (an any-order autoregressive objective), so one
trained checkpoint can emit a visit's ``m`` codes in any number ``K`` of blocks
between 1 (all codes in one step) and ``m`` (one code per step):

.. code-block:: python

    model.train_model(train_dataset, val_dataset)
    fast = model.generate(1000, steps=1)      # one step per visit
    four = model.generate(1000, steps=4)      # four steps per visit
    full = model.generate(1000, steps=None)   # one code per step

Because the checkpoint, the visit counts and the per-visit code counts are the
same at every setting, differences between the cohorts are due to the step
count alone. :func:`pyhealth.metrics.generative.read_step_budget` reads off the
smallest step count that recovers a target share of the fully sequential
co-occurrence structure.

The model factorises a patient as::

    p(patient)  = prod_t  p(continue | h_t) p(m_t | h_t) p(codes_t | m_t, h_t)

where ``h_t`` is a causal transformer's summary of visits before ``t``, ``m_t``
is the visit's code count, and the last factor is the any-order code head.
Only the last factor depends on the number of steps.

It consumes :class:`~pyhealth.tasks.EHRSequenceGenerationMIMIC3` (per-visit
code indices), the same task :class:`~pyhealth.models.GPT2` reads.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from pyhealth.datasets import get_dataloader
from pyhealth.models import BaseModel


def block_sizes(m: int, steps: Optional[int]) -> List[int]:
    """Splits a visit's ``m`` codes into ``min(steps, m)`` blocks.

    The split is as even as possible, with the remainder going to the earliest
    blocks. A step count above ``m`` is clamped to ``m``: a visit of three
    codes cannot spend more than three steps.

    Args:
        m: Number of codes in the visit.
        steps: Number of decoding steps, or ``None`` for one code per step.

    Returns:
        The block sizes in decoding order; they sum to ``m``. Empty if
        ``m <= 0``.

    Examples:
        >>> block_sizes(11, 3)
        [4, 4, 3]
        >>> block_sizes(5, 1)
        [5]
        >>> block_sizes(5, 9)
        [1, 1, 1, 1, 1]
        >>> block_sizes(3, None)
        [1, 1, 1]
    """
    m = int(m)
    if m <= 0:
        return []
    k = m if steps is None else int(max(1, min(int(steps), m)))
    base, rem = divmod(m, k)
    return [base + 1] * rem + [base] * (k - rem)


def gumbel_top_b(
    logits: torch.Tensor, b: int, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """Draws ``b`` distinct indices per row without replacement.

    Gumbel-top-b sampling: perturb the logits with Gumbel noise and take the
    ``b`` largest. This is sampling without replacement from the softmax of
    ``logits``. Entries at ``-inf`` (already-emitted codes) are never drawn.

    Args:
        logits: Float tensor ``(N, V)``.
        b: Number of indices to draw per row.
        generator: Optional random generator.

    Returns:
        LongTensor ``(N, b)`` of distinct indices per row.

    Examples:
        >>> logits = torch.tensor([[0.0, 0.0, float("-inf"), 0.0]])
        >>> sorted(gumbel_top_b(logits, 3).tolist()[0])
        [0, 1, 3]
    """
    noise = torch.empty_like(logits).exponential_(generator=generator).log().neg_()
    perturbed = torch.where(torch.isinf(logits), logits, logits + noise)
    return perturbed.topk(b, dim=-1).indices


def mask_emitted(
    logits: torch.Tensor, emitted: Optional[torch.Tensor], emitted_mask: torch.Tensor
) -> torch.Tensor:
    """Sets the logits of already-emitted codes to ``-inf``.

    Args:
        logits: Float tensor ``(N, V)``.
        emitted: LongTensor ``(N, R)`` of emitted code indices (padded), or
            ``None``.
        emitted_mask: BoolTensor ``(N, R)``, True where ``emitted`` is real.

    Returns:
        ``logits`` with emitted codes excluded.

    Examples:
        >>> out = mask_emitted(
        ...     torch.zeros(1, 3), torch.tensor([[1, 0]]), torch.tensor([[True, False]])
        ... )
        >>> out.tolist()
        [[0.0, -inf, 0.0]]
    """
    if emitted is None or emitted.shape[1] == 0:
        return logits
    n, v = logits.shape
    # Padded slots go to a scratch column. scatter_ is last-write-wins, so
    # folding padding onto a real column could erase a genuine exclusion.
    scratch = torch.full_like(emitted, v)
    idx = torch.where(emitted_mask, emitted.clamp(max=v - 1), scratch)
    hit = torch.zeros(n, v + 1, dtype=torch.bool, device=logits.device)
    hit.scatter_(1, idx, torch.ones_like(idx, dtype=torch.bool))
    return logits.masked_fill(hit[:, :v], float("-inf"))


def _encoder_layer(
    dim: int, n_heads: int, dropout: float
) -> nn.TransformerEncoderLayer:
    return nn.TransformerEncoderLayer(
        d_model=dim,
        nhead=n_heads,
        dim_feedforward=4 * dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )


class VisitEmbedder(nn.Module):
    """Embeds a visit as the mean of its code embeddings plus its code count.

    The mean is permutation-invariant, so a visit is treated as a set.

    Args:
        n_codes: Code vocabulary size; index ``n_codes`` is the padding slot.
        max_codes: Largest per-visit code count.
        dim: Embedding width.
    """

    def __init__(self, n_codes: int, max_codes: int, dim: int):
        super().__init__()
        self.code_emb = nn.Embedding(n_codes + 1, dim, padding_idx=n_codes)
        self.count_emb = nn.Embedding(max_codes + 1, dim)
        self.norm = nn.LayerNorm(dim)
        self.max_codes = max_codes

    def forward(self, codes: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """codes ``(B, T, M)`` padded with ``n_codes``, counts ``(B, T)``."""
        bag = self.code_emb(codes).sum(-2) / counts.clamp(min=1).unsqueeze(-1)
        return self.norm(bag + self.count_emb(counts.clamp(0, self.max_codes)))


class HistoryEncoder(nn.Module):
    """Strictly causal transformer over visit embeddings.

    Returns ``h`` of length ``T + 1``: ``h[:, t]`` has seen only visits before
    ``t`` (position 0 sees a learned start vector alone), so it is the context
    for generating visit ``t``.

    Args:
        dim: Model width.
        n_layers: Number of transformer layers.
        n_heads: Number of attention heads.
        dropout: Dropout rate.
        max_visits: Largest number of visits per patient.
    """

    def __init__(
        self, dim: int, n_layers: int, n_heads: int, dropout: float, max_visits: int
    ):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.start, std=0.02)
        self.pos = nn.Embedding(max_visits + 1, dim)
        self.encoder = nn.TransformerEncoder(
            _encoder_layer(dim, n_heads, dropout), n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(dim)
        self.max_visits = max_visits

    def forward(self, visits: torch.Tensor, visit_mask: torch.Tensor) -> torch.Tensor:
        """visits ``(B, T, d)``, visit_mask ``(B, T)`` bool -> ``(B, T + 1, d)``."""
        b, t, d = visits.shape
        x = torch.cat([self.start.expand(b, 1, d), visits], dim=1)
        positions = torch.arange(t + 1, device=visits.device).clamp(max=self.max_visits)
        x = x + self.pos(positions)[None]
        idx = torch.arange(t + 1, device=visits.device)
        causal = idx[None, :] > idx[:, None]  # True = may not attend
        padding = torch.cat(
            [torch.zeros(b, 1, dtype=torch.bool, device=visits.device), ~visit_mask],
            dim=1,
        )
        out = self.encoder(x, mask=causal, src_key_padding_mask=padding)
        return self.norm(out)


class AnyOrderCodeHead(nn.Module):
    """Distribution over the next code given a context and the emitted set.

    The tokens are the context followed by the emitted codes' embeddings, with
    no positional encoding, passed through a bidirectional transformer. The
    readout at the context position is therefore invariant to the order of the
    emitted codes, which is what lets one head serve every decoding order and
    every block size.

    Args:
        dim: Model width.
        n_codes: Code vocabulary size.
        n_layers: Number of transformer layers.
        n_heads: Number of attention heads.
        dropout: Dropout rate.
    """

    def __init__(
        self, dim: int, n_codes: int, n_layers: int, n_heads: int, dropout: float
    ):
        super().__init__()
        self.n_codes = n_codes
        self.context_proj = nn.Linear(dim, dim)
        self.code_emb = nn.Embedding(n_codes + 1, dim, padding_idx=n_codes)
        self.emitted_marker = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.emitted_marker, std=0.02)
        self.encoder = nn.TransformerEncoder(
            _encoder_layer(dim, n_heads, dropout), n_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, n_codes)

    def forward(
        self,
        context: torch.Tensor,
        emitted: Optional[torch.Tensor] = None,
        emitted_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """context ``(N, d)``, emitted ``(N, R)`` padded with ``n_codes``,
        emitted_mask ``(N, R)`` bool -> logits ``(N, n_codes)``."""
        n = context.shape[0]
        tokens = self.context_proj(context).unsqueeze(1)
        padding = torch.zeros(n, 1, dtype=torch.bool, device=context.device)
        if emitted is not None and emitted.shape[1] > 0:
            tokens = torch.cat(
                [tokens, self.code_emb(emitted) + self.emitted_marker], dim=1
            )
            padding = torch.cat([padding, ~emitted_mask], dim=1)
        z = self.encoder(tokens, src_key_padding_mask=padding)[:, 0]
        return self.out(self.norm(z))


class AnyOrderEHR(BaseModel):
    """Synthetic-EHR generator whose decoding step count is set at sampling time.

    A causal transformer summarises a patient's earlier visits. Three heads
    read that summary: whether another visit follows, how many codes it holds,
    and (the any-order head) which codes. The any-order head is trained with
    random masking, so at sampling time a visit's codes can be drawn in any
    number of blocks; see the module docstring.

    The model is unconditional (no labels): ``feature_keys == ["visits"]`` and
    ``label_keys == []``. Each visit is modelled as a set of distinct codes.

    Args:
        dataset: A fitted ``SampleDataset`` with a ``visits`` input processed
            by a nested-sequence processor (see
            :class:`~pyhealth.tasks.EHRSequenceGenerationMIMIC3`).
        embed_dim: Model width. Default: 256.
        n_heads: Attention heads; must divide ``embed_dim``. Default: 8.
        n_layers: Layers of the history encoder. Default: 4.
        head_layers: Layers of the any-order code head. Default: 2.
        dropout: Dropout rate. Default: 0.1.
        max_visits: Visits kept per patient; later ones are dropped.
            Default: 32.
        max_codes: Distinct codes kept per visit; a longer visit is truncated.
            Default: 64.
        batch_size: Training batch size. Default: 64.
        epochs: Number of training epochs. Default: 30.
        lr: Peak learning rate of AdamW. Default: 3e-4.
        save_dir: Directory for the checkpoint written by ``train_model``.
            Default: ``"./save/"``.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [
        ...     {"patient_id": "p1", "visits": [["A", "B"], ["C"]]},
        ...     {"patient_id": "p2", "visits": [["A"], ["B", "C"]]},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"visits": "nested_sequence"},
        ...     output_schema={},
        ... )
        >>> model = AnyOrderEHR(dataset, embed_dim=16, n_heads=2, n_layers=1)
        >>> patients = model.generate(num_samples=2, steps=1, device="cpu")
        >>> len(patients)
        2
    """

    CHECKPOINT_NAME = "anyorder_model"

    def __init__(
        self,
        dataset,
        embed_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        head_layers: int = 2,
        dropout: float = 0.1,
        max_visits: int = 32,
        max_codes: int = 64,
        batch_size: int = 64,
        epochs: int = 30,
        lr: float = 3e-4,
        save_dir: str = "./save/",
    ) -> None:
        super(AnyOrderEHR, self).__init__(dataset)

        if "visits" not in dataset.input_processors:
            raise ValueError(
                "AnyOrderEHR expects an input feature named 'visits' backed by a "
                "NestedSequenceProcessor (see EHRSequenceGenerationMIMIC3)."
            )
        if not hasattr(dataset.input_processors["visits"], "visit_code_ids"):
            raise ValueError(
                f"AnyOrderEHR needs a 'visits' processor that can invert its own "
                f"encoding (a visit_code_ids method); got "
                f"{type(dataset.input_processors['visits']).__name__}. Use "
                "NestedSequenceProcessor, via the EHRSequenceGenerationMIMIC3 task."
            )

        self.save_dir = save_dir
        self._batch_size = batch_size
        self._epochs = epochs
        self._lr = lr
        self.max_visits = int(max_visits)
        self.max_codes = int(max_codes)

        # Code vocab from the visits processor (<pad>=0 and <unk>=1 included).
        # Index n_codes is the model's own padding slot for code sets.
        self.visits_processor = dataset.input_processors["visits"]
        self.n_codes = self.visits_processor.vocab_size()
        blocked = [
            idx
            for code, idx in self.visits_processor.code_vocab.items()
            if code in ("<pad>", "<unk>")
        ]
        never = torch.zeros(self.n_codes, dtype=torch.bool)
        never[blocked] = True
        self.register_buffer("never_emit", never)
        self.n_emittable = int((~never).sum())

        self.embedder = VisitEmbedder(self.n_codes, self.max_codes, embed_dim)
        self.history = HistoryEncoder(
            embed_dim, n_layers, n_heads, dropout, self.max_visits
        )
        self.continue_head = nn.Linear(embed_dim, 1)
        self.count_head = nn.Linear(embed_dim, self.max_codes + 1)
        self.context_count_emb = nn.Embedding(self.max_codes + 1, embed_dim)
        self.context_proj = nn.Linear(2 * embed_dim, embed_dim)
        self.code_head = AnyOrderCodeHead(
            embed_dim, self.n_codes, head_layers, n_heads, dropout
        )

        self._mask_rng = np.random.default_rng(0)
        self.generation_stats_: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Encoding: visits tensor -> padded code sets
    # ------------------------------------------------------------------
    def _encode_visits(
        self, visits: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Turns the processor's visit tensor into padded per-visit code sets.

        Args:
            visits: Processed visit tensor ``(batch, n_visits, ...)``; each row
                is inverted with the processor's ``visit_code_ids``.

        Returns:
            codes: LongTensor ``(batch, T, M)`` of distinct code indices per
                visit, sorted, padded with ``n_codes``.
            counts: LongTensor ``(batch, T)``, codes per visit (0 on padding).
            visit_mask: BoolTensor ``(batch, T)``, True on real visits.
        """
        patients: List[List[List[int]]] = []
        for i in range(visits.shape[0]):
            rows = []
            for j in range(visits.shape[1]):
                ids = sorted(set(self.visits_processor.visit_code_ids(visits[i, j])))
                if ids:
                    rows.append(ids[: self.max_codes])
            patients.append(rows[: self.max_visits])
        t = max(1, max(len(p) for p in patients))
        m = max(1, max((len(v) for p in patients for v in p), default=1))
        codes = torch.full((len(patients), t, m), self.n_codes, dtype=torch.long)
        counts = torch.zeros((len(patients), t), dtype=torch.long)
        for i, patient in enumerate(patients):
            for j, ids in enumerate(patient):
                codes[i, j, : len(ids)] = torch.tensor(ids)
                counts[i, j] = len(ids)
        codes, counts = codes.to(self.device), counts.to(self.device)
        return codes, counts, counts > 0

    def _context(self, h: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """Code-head context of a visit: its history summary and its count."""
        count_emb = self.context_count_emb(counts.clamp(0, self.max_codes))
        return self.context_proj(torch.cat([h, count_emb], dim=-1))

    # ------------------------------------------------------------------
    # forward -- required by BaseModel
    # ------------------------------------------------------------------
    def forward(self, visits: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        """Computes the training loss of a batch.

        The loss is the sum of three terms: the any-order code loss, the
        cross-entropy of each visit's code count, and the binary cross-entropy
        of whether another visit follows.

        For the code loss, each visit draws a random number of its codes to
        reveal, uniformly at random; the head is asked for the remaining codes
        and the mean log-probability over them is scaled by the visit's code
        count. Its expectation is the any-order autoregressive log-likelihood
        of the visit's code set, averaged over orderings.

        Args:
            visits: Processed visit tensor from the nested ``visits``
                processor.
            **kwargs: Any other batch keys are ignored.

        Returns:
            Dict with ``loss`` (scalar) and its parts ``loss_codes``,
            ``loss_count`` and ``loss_continue``.
        """
        codes, counts, visit_mask = self._encode_visits(visits.to(self.device))
        b, t = counts.shape
        h = self.history(self.embedder(codes, counts), visit_mask)  # (B, T+1, d)

        # Does another visit follow? Position t is asked "does visit t exist".
        n_visits = visit_mask.sum(1, keepdim=True)
        position = torch.arange(t + 1, device=self.device)[None, :]
        target = (position < n_visits).float()
        valid = position <= n_visits.clamp(max=t)
        cont = F.binary_cross_entropy_with_logits(
            self.continue_head(h).squeeze(-1), target, reduction="none"
        )
        loss_continue = (cont * valid).sum() / valid.sum().clamp(min=1)

        bi, ti = torch.nonzero(visit_mask, as_tuple=True)
        h_v, m_v, codes_v = h[bi, ti], counts[bi, ti], codes[bi, ti]
        loss_count = F.cross_entropy(self.count_head(h_v), m_v)

        # Random masking: reveal r ~ Uniform{0..m-1} codes of each visit.
        n, width = codes_v.shape
        m_np = m_v.cpu().numpy()
        revealed_pos = np.zeros((n, width), dtype=bool)
        for i, m in enumerate(m_np):
            r = int(self._mask_rng.integers(0, int(m)))
            revealed_pos[i, self._mask_rng.permutation(int(m))[:r]] = True
        revealed_pos = torch.from_numpy(revealed_pos).to(self.device)
        real = codes_v < self.n_codes
        emitted = torch.where(
            revealed_pos, codes_v, torch.full_like(codes_v, self.n_codes)
        )
        logits = self.code_head(self._context(h_v, m_v), emitted, revealed_pos)
        logp = F.log_softmax(mask_emitted(logits.float(), emitted, revealed_pos), -1)
        targets = real & ~revealed_pos
        picked = torch.gather(logp, 1, codes_v.masked_fill(~real, 0))
        # Select, do not multiply: revealed codes carry -inf and 0 * -inf is NaN.
        picked = torch.where(targets, picked, torch.zeros_like(picked))
        per_visit = -(m_v.float() / targets.sum(1).clamp(min=1)) * picked.sum(1)
        loss_codes = per_visit.mean()

        loss = loss_codes + loss_count + loss_continue
        return {
            "loss": loss,
            "loss_codes": loss_codes.detach(),
            "loss_count": loss_count.detach(),
            "loss_continue": loss_continue.detach(),
        }

    # ------------------------------------------------------------------
    # Custom training loop
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_device(device=None) -> torch.device:
        """Resolve a user-supplied device, defaulting to CUDA when available."""
        if device is None:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _mean_loss(self, dataset) -> float:
        loader = get_dataloader(dataset, batch_size=self._batch_size, shuffle=False)
        losses = []
        with torch.no_grad():
            for batch in loader:
                losses.append(self(batch["visits"])["loss"].item())
        return float(np.mean(losses))

    def train_model(self, train_dataset, val_dataset=None, device=None) -> None:
        """Trains the model with a custom loop.

        Named ``train_model`` (not ``train``) to avoid shadowing
        ``nn.Module.train()``. Uses AdamW with gradient clipping. When
        ``val_dataset`` is given, the validation loss is computed after each
        epoch, the best checkpoint is saved to ``self.save_dir`` and reloaded
        at the end, so the model that generates is the best-validation one and
        not the last one. Without it, the final weights are saved.

        Args:
            train_dataset: ``SampleDataset`` for training.
            val_dataset: Optional ``SampleDataset`` for validation.
            device: Device to train on, e.g. ``"cuda"``, ``"cuda:1"``, or
                ``"cpu"``. If ``None`` (default), uses CUDA when available and
                falls back to CPU.
        """
        device = self._resolve_device(device)
        self.to(device)
        print(f"Training on: {device}")

        os.makedirs(self.save_dir, exist_ok=True)
        checkpoint_path = os.path.join(self.save_dir, self.CHECKPOINT_NAME)
        optimizer = torch.optim.AdamW(self.parameters(), lr=self._lr, weight_decay=0.01)
        train_loader = get_dataloader(
            train_dataset, batch_size=self._batch_size, shuffle=True
        )

        best = float("inf")
        for epoch in tqdm(range(self._epochs), desc="Epochs"):
            self.train()
            batch_iter = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
            for batch in batch_iter:
                optimizer.zero_grad()
                loss = self(batch["visits"])["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
                optimizer.step()
                batch_iter.set_postfix(loss=f"{loss.item():.4f}")

            if val_dataset is not None:
                self.eval()
                val_loss = self._mean_loss(val_dataset)
                print(f"Epoch {epoch} Validation Loss: {val_loss:.7f}")
                if val_loss < best:
                    best = val_loss
                    self.save_model(checkpoint_path)
                    print("------------ Save best model ------------")

        if val_dataset is not None and os.path.exists(checkpoint_path):
            self.load_model(checkpoint_path)
        else:
            self.save_model(checkpoint_path)
        self.eval()

    def save_model(self, path: str) -> None:
        """Saves the model weights.

        Args:
            path: File to write.
        """
        torch.save({"model": self.state_dict()}, path)

    def load_model(self, path: str) -> None:
        """Loads weights written by :meth:`save_model`.

        Args:
            path: File to read.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.load_state_dict(checkpoint["model"])

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------
    def _decode_visit(
        self,
        context: torch.Tensor,
        counts: torch.Tensor,
        steps: Optional[int],
        generator: Optional[torch.Generator],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draws one visit's codes for a batch of patients in blocks.

        The same rule at every step count: take the head's distribution given
        the codes emitted so far, exclude those codes, and draw the next block
        without replacement. With one step the whole visit is one block; with
        one code per step this is ordinary sequential sampling.

        Args:
            context: Code-head context ``(N, d)``.
            counts: Codes to emit per row ``(N,)``.
            steps: Decoding steps per visit, or ``None`` for one code per step.
            generator: Random generator of the code draws.

        Returns:
            ``(emitted, emitted_mask, steps_used)``: emitted code indices
            ``(N, M)`` padded with ``n_codes``, their mask, and the number of
            head calls each row used.
        """
        n = context.shape[0]
        count_list = counts.tolist()
        width = max(1, max(count_list, default=1))
        schedules = [block_sizes(m, steps) for m in count_list]
        n_steps = max((len(s) for s in schedules), default=0)
        blocks = torch.zeros((n, max(n_steps, 1)), dtype=torch.long, device=self.device)
        for i, sizes in enumerate(schedules):
            if sizes:
                blocks[i, : len(sizes)] = torch.tensor(sizes, device=self.device)

        emitted = torch.full(
            (n, width), self.n_codes, dtype=torch.long, device=self.device
        )
        emitted_mask = torch.zeros((n, width), dtype=torch.bool, device=self.device)
        filled = torch.zeros(n, dtype=torch.long, device=self.device)
        steps_used = torch.zeros(n, dtype=torch.long, device=self.device)
        for j in range(n_steps):
            size = blocks[:, j]
            largest = int(size.max())
            if largest == 0:
                continue
            logits = self.code_head(context, emitted, emitted_mask).float()
            logits = logits.masked_fill(self.never_emit[None, :], float("-inf"))
            logits = mask_emitted(logits, emitted, emitted_mask)
            pick = gumbel_top_b(logits, largest, generator)
            offset = torch.arange(largest, device=self.device)[None, :]
            take = offset < size[:, None]
            cols = (filled[:, None] + offset).clamp(max=width - 1)
            emitted.scatter_(1, cols, torch.where(take, pick, emitted.gather(1, cols)))
            emitted_mask.scatter_(1, cols, take | emitted_mask.gather(1, cols))
            filled = filled + size
            steps_used = steps_used + (size > 0).long()
        return emitted, emitted_mask, steps_used

    @torch.no_grad()
    def generate(
        self,
        num_samples: int,
        steps: Optional[int] = None,
        device=None,
        batch_size: int = 256,
        seed: Optional[int] = None,
    ) -> List[Dict]:
        """Generates synthetic patients at a chosen decoding step count.

        Visits are generated one after another. For each visit the model
        decides whether it exists, draws its code count ``m``, and then draws
        its ``m`` codes in ``min(steps, m)`` blocks; codes in one block are
        drawn together and cannot condition on each other.

        Visit counts and code counts come from heads that do not depend on
        ``steps``, and they use a random stream separate from the code draws.
        With a fixed ``seed``, cohorts generated at different step counts
        therefore share their first-visit code counts exactly and differ only
        through the codes drawn.

        After the call, ``self.generation_stats_`` holds ``mean_steps`` (code
        head calls per visit), ``mean_codes`` (codes per visit) and
        ``n_visits``.

        Args:
            num_samples: Number of synthetic patients to generate.
            steps: Decoding steps per visit. ``1`` emits every code of a visit
                at once; ``None`` (default) emits one code per step. A visit
                with fewer codes than ``steps`` uses one step per code.
            device: Device to generate on, e.g. ``"cuda"``, ``"cuda:1"``, or
                ``"cpu"``. If ``None`` (default), uses CUDA when available and
                falls back to CPU.
            batch_size: Patients generated in parallel.
            seed: Optional seed for reproducible generation.

        Returns:
            List of dicts, each ``{"patient_id": "synthetic_i",
            "visits": [[code, ...], ...]}``. Every patient has at least one
            visit and every visit at least one code.

        Raises:
            ValueError: If ``steps`` is given and is below 1.
        """
        if steps is not None and int(steps) < 1:
            raise ValueError("steps must be at least 1, or None for one code per step")
        device = self._resolve_device(device)
        self.to(device)
        self.eval()

        structure_rng = torch.Generator(device=device)
        code_rng = torch.Generator(device=device)
        base_seed = int(torch.seed()) if seed is None else int(seed)
        structure_rng.manual_seed(base_seed % (2**63 - 1))
        code_rng.manual_seed((base_seed + 10_000_019) % (2**63 - 1))

        index_to_code = {v: k for k, v in self.visits_processor.code_vocab.items()}
        out: List[Dict] = []
        total_steps, total_codes, total_visits = 0, 0, 0
        pbar = tqdm(total=num_samples, desc="Generating patients")
        while len(out) < num_samples:
            b = min(int(batch_size), num_samples - len(out))
            alive = torch.ones(b, dtype=torch.bool, device=device)
            codes = torch.full(
                (b, 0, self.max_codes), self.n_codes, dtype=torch.long, device=device
            )
            counts = torch.zeros((b, 0), dtype=torch.long, device=device)
            patients: List[List[List[str]]] = [[] for _ in range(b)]

            for t in range(self.max_visits):
                h = self.history(self.embedder(codes, counts), counts > 0)[:, t]
                if t > 0:  # every patient has a first visit
                    p_continue = torch.sigmoid(self.continue_head(h).squeeze(-1))
                    draw = torch.rand(b, device=device, generator=structure_rng)
                    alive = alive & (draw < p_continue)
                    if not bool(alive.any()):
                        break
                count_probs = F.softmax(self.count_head(h).float(), dim=-1)
                count_probs[:, 0] = 0.0  # a visit holds at least one code
                # ...and no more distinct codes than the vocabulary has.
                count_probs[:, self.n_emittable + 1 :] = 0.0
                empty = count_probs.sum(-1, keepdim=True) == 0
                count_probs = count_probs + 1e-12 * empty
                m = torch.multinomial(count_probs, 1, generator=structure_rng)
                m = torch.where(alive, m.squeeze(-1), torch.zeros_like(m.squeeze(-1)))

                emitted, emitted_mask, used = self._decode_visit(
                    self._context(h, m), m, steps, code_rng
                )
                total_steps += int(used.sum())
                total_codes += int(m.sum())
                total_visits += int(alive.sum())

                row = torch.full(
                    (b, self.max_codes), self.n_codes, dtype=torch.long, device=device
                )
                row[:, : emitted.shape[1]] = torch.where(
                    emitted_mask, emitted, torch.full_like(emitted, self.n_codes)
                )
                codes = torch.cat([codes, row[:, None, :]], dim=1)
                counts = torch.cat([counts, m[:, None]], dim=1)
                for i in torch.nonzero(alive).flatten().tolist():
                    ids = emitted[i][emitted_mask[i]].tolist()
                    visit = [index_to_code[c] for c in sorted(ids)]
                    if visit:
                        patients[i].append(visit)

            for visits in patients:
                out.append({"patient_id": f"synthetic_{len(out)}", "visits": visits})
            pbar.update(b)
        pbar.close()

        self.generation_stats_ = {
            "mean_steps": total_steps / max(total_visits, 1),
            "mean_codes": total_codes / max(total_visits, 1),
            "n_visits": float(total_visits),
        }
        return out
