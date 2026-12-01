"""Muon whose Newton-Schulz passes run batched across same-shaped matrices.

The reference ``torch.optim.Muon`` steps one 2D parameter at a time. A draft
backbone is built from a handful of repeated shapes (Q/K/V/O, gate/up/down),
so for a small verifier that becomes dozens of tiny GEMMs per Newton-Schulz
iteration and the step is launch-bound rather than math-bound.

Parameters that share a shape, dtype, and device are stacked and orthogonalized
with batched GEMMs. Each matrix still gets its own norm, momentum buffer,
learning-rate adjustment, and weight decay, so the update is the same one the
reference computes per matrix. Groups of one, DTensors, and mixed dtypes take
the reference path unchanged.
"""

import torch
from torch import Tensor
from torch.distributed.tensor import DTensor
from torch.optim._muon import (
    _adjust_lr,
    _to_scalar,
    _zeropower_via_newtonschulz,
)

__all__ = ["Muon", "zeropower_via_newtonschulz"]

_MATRIX_NDIM = 2
# A group of one is the reference path; stacking it only adds copies.
_MIN_BATCH = 2
_MAX_NS_STEPS = 100
_NS_COEFFICIENT_COUNT = 3


def zeropower_via_newtonschulz(
    grad: Tensor, ns_coefficients: tuple[float, float, float], ns_steps: int, eps: float
) -> Tensor:
    """Newton-Schulz orthogonalization over a ``[B, rows, cols]`` batch.

    Equivalent to calling ``torch.optim._muon._zeropower_via_newtonschulz`` on
    each matrix: the norm is taken per matrix and every GEMM is independent
    within the batch.
    """
    if ns_steps >= _MAX_NS_STEPS:
        raise ValueError(
            "Number of steps must be less than 100 for computational efficiency"
        )
    if grad.ndim != 3:
        raise ValueError("Input tensor gradient must be a 3D batched matrix")
    if len(ns_coefficients) != _NS_COEFFICIENT_COUNT:
        raise ValueError("Coefficients must be a tuple of exactly 3 values")
    a, b, c = ns_coefficients
    ortho_grad = grad.bfloat16()
    if ortho_grad.size(1) > ortho_grad.size(2):
        ortho_grad = ortho_grad.transpose(1, 2)
    # Each matrix in the batch has its own spectral norm.
    norms = ortho_grad.flatten(1).norm(dim=1).clamp(min=eps)
    ortho_grad.div_(norms.view(-1, 1, 1))
    for _ in range(ns_steps):
        gram_matrix = torch.bmm(ortho_grad, ortho_grad.transpose(1, 2))
        gram_update = torch.baddbmm(
            gram_matrix, gram_matrix, gram_matrix, beta=b, alpha=c
        )
        ortho_grad = torch.baddbmm(ortho_grad, gram_update, ortho_grad, beta=a)
    if grad.size(1) > grad.size(2):
        ortho_grad = ortho_grad.transpose(1, 2)
    return ortho_grad


def _single_update(
    param: Tensor,
    grad: Tensor,
    buf: Tensor,
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
) -> None:
    """The reference per-parameter update."""
    buf.lerp_(grad, 1 - momentum)
    update = grad.lerp(buf, momentum) if nesterov else buf
    update = _zeropower_via_newtonschulz(update, ns_coefficients, ns_steps, eps)
    adjusted_lr = _adjust_lr(lr, adjust_lr_fn, param.shape)
    param.mul_(1 - lr * weight_decay)
    param.add_(update, alpha=-adjusted_lr)


def _group_key(
    param: Tensor, grad: Tensor, buf: Tensor
) -> tuple[tuple[int, ...], torch.dtype, torch.dtype, torch.dtype, torch.device, bool]:
    return (
        tuple(param.shape),
        param.dtype,
        grad.dtype,
        buf.dtype,
        param.device,
        isinstance(param, DTensor),
    )


def _batched_update(
    params: list[Tensor],
    grads: list[Tensor],
    bufs: list[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
) -> None:
    """Batched reference update for parameters that share a shape and dtype."""
    # Update momentum in the state buffers themselves and drive the per-parameter
    # weight decay / update with foreach kernels. The stacked tensor is the only
    # full-shape copy needed (Newton-Schulz wants a batched matrix); the previous
    # form also stacked the buffers, lerped out-of-place, and copied the rows back,
    # which becomes dozens of small launches for a multi-layer draft.
    torch._foreach_lerp_(bufs, grads, 1 - momentum)
    updates = torch._foreach_lerp(grads, bufs, momentum) if nesterov else bufs
    update = zeropower_via_newtonschulz(
        torch.stack(updates), ns_coefficients, ns_steps, eps
    )

    adjusted_lr = _adjust_lr(lr, adjust_lr_fn, params[0].shape)
    decay = 1 - lr * weight_decay
    torch._foreach_mul_(params, decay)
    torch._foreach_add_(params, list(update.unbind(0)), alpha=-adjusted_lr)


def _muon_update(
    params: list[Tensor],
    grads: list[Tensor],
    muon_momentum_bufs: list[Tensor],
    *,
    lr: float,
    weight_decay: float,
    momentum: float,
    nesterov: bool,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
    adjust_lr_fn: str | None,
    has_complex: bool,
) -> None:
    lr = _to_scalar(lr)
    if has_complex:
        raise ValueError("Complex parameters are not supported")

    groups: dict[tuple, list[int]] = {}
    for i, (param, grad, buf) in enumerate(
        zip(params, grads, muon_momentum_bufs, strict=True)
    ):
        if grad.ndim != _MATRIX_NDIM:
            raise ValueError("Param gradient must be a 2D matrix")
        groups.setdefault(_group_key(param, grad, buf), []).append(i)

    for indices in groups.values():
        if len(indices) >= _MIN_BATCH and not isinstance(params[indices[0]], DTensor):
            _batched_update(
                [params[i] for i in indices],
                [grads[i] for i in indices],
                [muon_momentum_bufs[i] for i in indices],
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=nesterov,
                ns_coefficients=ns_coefficients,
                ns_steps=ns_steps,
                eps=eps,
                adjust_lr_fn=adjust_lr_fn,
            )
            continue
        for i in indices:
            _single_update(
                params[i],
                grads[i],
                muon_momentum_bufs[i],
                lr=lr,
                weight_decay=weight_decay,
                momentum=momentum,
                nesterov=nesterov,
                ns_coefficients=ns_coefficients,
                ns_steps=ns_steps,
                eps=eps,
                adjust_lr_fn=adjust_lr_fn,
            )


class Muon(torch.optim.Muon):
    """``torch.optim.Muon`` that batches its Newton-Schulz GEMMs by shape.

    State layout (``momentum_buffer``), the update rule, and the learning-rate
    adjustment are upstream's. Only the orthogonalization is reorganized.
    """

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            params: list[Tensor] = []
            grads: list[Tensor] = []
            momentum_bufs: list[Tensor] = []
            has_complex = self._init_group(group, params, grads, momentum_bufs)

            _muon_update(
                params,
                grads,
                momentum_bufs,
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                momentum=group["momentum"],
                nesterov=group["nesterov"],
                ns_coefficients=group["ns_coefficients"],
                ns_steps=group["ns_steps"],
                eps=group["eps"],
                adjust_lr_fn=group["adjust_lr_fn"],
                has_complex=has_complex,
            )
        return loss
