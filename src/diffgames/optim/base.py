#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 12:02:52 2026

@author: danish
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
import torch
from torch import Tensor


class GameOptimizer(ABC):
    """Base class for gradient-based optimizers in two-player zero-sum games.

    Solves continuous min-max problems of the form:
        min_x max_y f(x, y)

    Subclasses must implement :meth:`step`, which takes a ``closure`` callable
    computing the scalar objective ``f(x, y)`` (forward pass only, without
    calling ``.backward()``).
    """

    def __init__(
        self,
        params_x: Iterable[Tensor],
        params_y: Iterable[Tensor],
        lr: float = 1e-2,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}. Must be >= 0.")

        self.params_x: list[Tensor] = self._prepare_params(params_x, "params_x")
        self.params_y: list[Tensor] = self._prepare_params(params_y, "params_y")
        self._check_disjoint(self.params_x, self.params_y)
        self.lr: float = float(lr)

    @staticmethod
    def _prepare_params(params: Iterable[Tensor], name: str) -> list[Tensor]:
        if isinstance(params, Tensor):
            raise TypeError(
                f"{name} must be an iterable of Tensors (e.g. [x] or "
                f"model.parameters()), not a single Tensor."
            )

        param_list = list(params)
        if not param_list:
            raise ValueError(f"{name} must not be empty.")

        for p in param_list:
            if not isinstance(p, Tensor):
                raise TypeError(
                    f"All elements of {name} must be torch.Tensor, "
                    f"got {type(p).__name__}."
                )
        return param_list

    @staticmethod
    def _check_disjoint(params_x: list[Tensor], params_y: list[Tensor]) -> None:
        ids_x = {id(p) for p in params_x}
        ids_y = {id(p) for p in params_y}
        if ids_x & ids_y:
            raise ValueError(
                "params_x and params_y must be disjoint: the same parameter "
                "cannot belong to both players."
            )

    def _eval_closure(self, closure: Callable[[], Tensor]) -> Tensor:
        if not callable(closure):
            raise TypeError("closure must be a callable returning a scalar Tensor.")

        loss = closure()
        if not isinstance(loss, Tensor) or loss.numel() != 1:
            raise ValueError(
                "closure() must return a scalar Tensor with a single element."
            )
        return loss

    def _compute_grads(
        self,
        loss: Tensor,
        create_graph: bool = False,
    ) -> tuple[list[Tensor | None], list[Tensor | None]]:
        """Compute gradients of ``loss`` w.r.t. ``params_x`` and ``params_y``.

        Safely handles frozen parameters (``requires_grad=False``) and
        parameters unused in ``loss`` by returning ``None`` at their positions.
        """
        active_x = [(i, p) for i, p in enumerate(self.params_x) if p.requires_grad]
        active_y = [(i, p) for i, p in enumerate(self.params_y) if p.requires_grad]

        grads_x: list[Tensor | None] = [None] * len(self.params_x)
        grads_y: list[Tensor | None] = [None] * len(self.params_y)

        active_params = [p for _, p in active_x] + [p for _, p in active_y]
        if not active_params or not loss.requires_grad:
            return grads_x, grads_y

        raw_grads = torch.autograd.grad(
            loss,
            active_params,
            create_graph=create_graph,
            allow_unused=True,
        )

        n_x = len(active_x)
        for (idx, _), g in zip(active_x, raw_grads[:n_x]):
            grads_x[idx] = g
        for (idx, _), g in zip(active_y, raw_grads[n_x:]):
            grads_y[idx] = g

        return grads_x, grads_y
    
    @staticmethod
    def _half_squared_norm(grads: list[Tensor | None]) -> Tensor | None:
        """Compute 0.5 * sum(||g||^2) over non-None gradients."""
        valid_grads = [g for g in grads if g is not None]
        if not valid_grads:
            return None

        total = torch.sum(valid_grads[0] * valid_grads[0])
        for g in valid_grads[1:]:
            total = total + torch.sum(g * g)
        return 0.5 * total

    @staticmethod
    def _compute_second_order_grads(
        scalar: Tensor | None,
        params: list[Tensor],
        retain_graph: bool = False,
    ) -> list[Tensor | None]:
        """Safely differentiate a scalar (built from first-order grads) w.r.t. params."""
        result: list[Tensor | None] = [None] * len(params)
        if scalar is None or not scalar.requires_grad:
            return result

        active = [(i, p) for i, p in enumerate(params) if p.requires_grad]
        if not active:
            return result

        raw_grads = torch.autograd.grad(
            scalar,
            [p for _, p in active],
            retain_graph=retain_graph,
            allow_unused=True,
        )
        for (idx, _), g in zip(active, raw_grads):
            result[idx] = g
        return result

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Clear ``.grad`` attributes on all managed parameters."""
        for p in self.params_x + self.params_y:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    @abstractmethod
    def step(self, closure: Callable[[], Tensor]) -> Tensor:
        """Perform a single optimization step and return the detached loss."""