#!/usr/bin/env python3

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.autograd import Function
from torch.autograd.function import FunctionCtx


def _normal_pdf_cdf_ratio(z: Tensor) -> Tensor:
    r"""
    Compute :math:`\phi(z) / \Phi(z)`, the derivative of :math:`\log \Phi(z)`.

    `phi(z) / Phi(z)` underflows (and its logarithm cancels) for negative z, so use the scaled complementary error
    function there. The derivative of erfcx loses `z^2 * eps` in the far tail, where the asymptotic series is exact
    to double precision.
    """
    tail, positive = z < -50, z >= 0
    middle = ~(tail | positive)
    z_pos, z_mid, z_tail = z.where(positive, 0.0), z.where(middle, -1.0), z.where(tail, -50.0)
    ratio_pos = torch.exp(-0.5 * z_pos.square() - torch.special.log_ndtr(z_pos) - 0.5 * math.log(2 * math.pi))
    ratio_mid = math.sqrt(2 / math.pi) / torch.special.erfcx(-z_mid / math.sqrt(2))
    t = z_tail.reciprocal().square()
    ratio_tail = -z_tail / (1 - t * (1 - 3 * t * (1 - 5 * t * (1 - 7 * t))))
    return torch.where(positive, ratio_pos, torch.where(tail, ratio_tail, ratio_mid))


class LogNormalCDF(Function):
    @staticmethod
    def forward(ctx: FunctionCtx, z: Tensor) -> Tensor:
        ctx.save_for_backward(z)
        return torch.special.log_ndtr(z)

    @staticmethod
    def backward(ctx: FunctionCtx, grad_output: Tensor) -> Tensor:
        (z,) = ctx.saved_tensors
        # Recompute from z rather than a cached forward approximation so that
        # differentiating backward retains the derivative of the Mills ratio.
        return grad_output * _normal_pdf_cdf_ratio(z)
