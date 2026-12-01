"""Optimizer construction for speculator training.

Provides a single entry point, :func:`build_optimizers`, that returns the list of
optimizers the trainer should drive. The default ("adamw") returns a single AdamW
optimizer over all parameters, preserving the historical behavior. The "muon" option
returns two optimizers: ``torch.optim.Muon`` over the 2D weight matrices (which is all
Muon supports) and ``torch.optim.AdamW`` over everything else (norms, biases, and the
embedding / LM-head matrices, following standard Muon practice).

Muon works transparently for both single-GPU and multi-GPU (FSDP2) training: when the
model is sharded with ``fully_shard`` the parameters become ``DTensor``s and Muon's
Newton-Schulz orthogonalization dispatches across ranks automatically.

AdamW runs its update in a single fused kernel by default. ``--optimizer-implementation
eager`` selects PyTorch's default (foreach) path instead, for accelerators or dtypes
where the fused kernel is unsupported.
"""

import logging
import math

import torch
from torch import Tensor
from torch.nn import Module

logger = logging.getLogger("speculators")

# Names of parameters that are 2D but should still be optimized with AdamW rather than
# Muon, following the convention from Keller Jordan's Muon (embeddings, embedding-like
# codebooks, Markov vocabulary factors, and output heads are excluded from the
# orthogonalized update).
_ADAMW_NAME_HINTS = (
    "embed_tokens",
    "lm_head",
    "codebook",
    "markov_w1",
    "markov_w2",
)

# Muon only orthogonalizes 2D weight matrices.
_MATRIX_NDIM = 2


def split_named_params_for_muon(
    model: Module,
) -> tuple[list[tuple[str, Tensor]], list[tuple[str, Tensor]]]:
    """Split a model's trainable parameters into Muon and AdamW groups.

    A parameter goes to Muon iff it requires gradients, is a 2D matrix with both
    dimensions > 1, and is not an embedding, codebook, or vocabulary-output weight;
    everything else goes to AdamW. Degenerate 2D weights (``[1, N]`` / ``[N, 1]``
    vectors) route to AdamW -- Muon orthogonalizes matrices, not vectors, and crashes
    on them under FSDP2.

    :param model: The model whose parameters should be partitioned.
    :return: A ``(muon_params, adamw_params)`` tuple of named parameter lists.
    """
    muon_params: list[tuple[str, Tensor]] = []
    adamw_params: list[tuple[str, Tensor]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim == _MATRIX_NDIM
            and min(param.shape) > 1  # exclude degenerate [1, N] / [N, 1] vectors
            and not any(hint in name for hint in _ADAMW_NAME_HINTS)
        ):
            muon_params.append((name, param))
        else:
            adamw_params.append((name, param))
    return muon_params, adamw_params


def _adjust_muon_lr(lr: float, adjust_lr_fn: str | None, param_shape) -> float:
    """Learning-rate scaling for a Muon matrix update (matches torch.optim.Muon)."""
    rows, cols = param_shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        adjusted_ratio = math.sqrt(max(1, rows / cols))
    elif adjust_lr_fn == "match_rms_adamw":
        adjusted_ratio = 0.2 * math.sqrt(max(rows, cols))
    else:
        adjusted_ratio = 1.0
    return lr * adjusted_ratio


class BatchedMuon(torch.optim.Muon):
    """Muon that orthogonalizes same-shape matrices with batched matmuls.

    ``torch.optim.Muon`` runs Newton-Schulz one matrix at a time. Each matrix's
    iteration is a chain of small GEMMs, so the GPU is underutilized and the
    update is launch-bound. This subclass stacks parameters that share a shape,
    performs the same Newton-Schulz polynomial with ``bmm``/``baddbmm``, then
    scatters the updates back. Momentum, the Nesterov combination, weight
    decay, and the per-shape learning-rate adjustment are identical to the
    single-tensor implementation, so the optimizer update is mathematically
    equivalent; only the float rounding order inside the batched GEMMs differs.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            if isinstance(lr, Tensor):
                lr = lr.item()
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_coefficients = group["ns_coefficients"]
            eps = group["eps"]
            ns_steps = group["ns_steps"]
            adjust_lr_fn = group["adjust_lr_fn"]

            params: list[Tensor] = []
            grads: list[Tensor] = []
            bufs: list[Tensor] = []
            self._init_group(group, params, grads, bufs)
            if not params:
                continue

            torch._foreach_lerp_(bufs, grads, 1 - momentum)
            updates = (
                torch._foreach_lerp(grads, bufs, momentum) if nesterov else bufs
            )

            # Group by the orientation Newton-Schulz works in: rows <= cols.
            grouped: dict[tuple[int, ...], list[int]] = {}
            transposed: dict[int, bool] = {}
            for idx, param in enumerate(params):
                transpose = param.size(0) > param.size(1)
                transposed[idx] = transpose
                normalized = tuple(reversed(param.shape)) if transpose else tuple(
                    param.shape
                )
                grouped.setdefault(normalized, []).append(idx)

            a, b, c = ns_coefficients
            for indices in grouped.values():
                stacked = torch.stack(
                    [
                        updates[i].to(torch.bfloat16).T
                        if transposed[i]
                        else updates[i].to(torch.bfloat16)
                        for i in indices
                    ]
                )
                norms = stacked.flatten(1).norm(dim=1).clamp(min=eps)
                stacked.div_(norms.view(-1, 1, 1))
                for _ in range(ns_steps):
                    gram = torch.bmm(stacked, stacked.transpose(1, 2))
                    gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                    stacked = torch.baddbmm(stacked, gram_update, stacked, beta=a)

                for j, idx in enumerate(indices):
                    update = stacked[j].T if transposed[idx] else stacked[j]
                    param = params[idx]
                    adjusted_lr = _adjust_muon_lr(lr, adjust_lr_fn, param.shape)
                    param.mul_(1 - lr * weight_decay)
                    param.add_(update, alpha=-adjusted_lr)

        return loss


def build_optimizers(model: Module, config) -> list[torch.optim.Optimizer]:
    """Build the optimizer(s) for a training run based on ``config.optimizer``.

    :param model: The model to optimize.
    :param config: A ``TrainerConfig`` holding the optimizer hyperparameters.
    :return: A list of optimizers for the trainer to step in tandem. The default
        "adamw" returns a single optimizer; "muon" returns ``[Muon, AdamW]``.
    """
    fused = config.optimizer_implementation == "fused"

    if config.optimizer == "adamw":
        return [
            torch.optim.AdamW(
                model.named_parameters(),
                lr=config.lr,
                weight_decay=config.weight_decay,
                fused=fused,
            )
        ]

    if config.optimizer == "muon":
        muon_params, adamw_params = split_named_params_for_muon(model)
        logger.info(
            "Muon optimizer: %d 2D params via Muon, %d params via AdamW.",
            len(muon_params),
            len(adamw_params),
        )

        optimizers: list[torch.optim.Optimizer] = []
        if muon_params:
            optimizers.append(
                BatchedMuon(
                    muon_params,
                    lr=config.muon_lr,
                    momentum=config.muon_momentum,
                    weight_decay=config.muon_weight_decay,
                    ns_steps=config.muon_ns_steps,
                    adjust_lr_fn=config.muon_adjust_lr_fn,
                )
            )
        if adamw_params:
            optimizers.append(
                torch.optim.AdamW(
                    adamw_params,
                    lr=config.lr,
                    weight_decay=config.weight_decay,
                    fused=fused,
                )
            )
        if not optimizers:
            raise ValueError("No trainable parameters found to optimize.")
        return optimizers

    raise ValueError(f"Unsupported optimizer: {config.optimizer!r}")
