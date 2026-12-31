#!/usr/bin/env python3

from __future__ import annotations

import torch
from linear_operator.operators import (
    LinearOperator,
    LowRankRootLinearOperator,
    MatmulLinearOperator,
    RootLinearOperator,
)
from torch import Tensor

from ..constraints import Interval, Positive
from ..models import exact_prediction_strategies
from ..priors import Prior
from .kernel import Kernel


class LinearKernel(Kernel):
    r"""
    Computes a covariance matrix based on the Linear kernel
    between inputs :math:`\mathbf{x_1}` and :math:`\mathbf{x_2}`:

    .. math::
        \begin{equation*}
            k_\text{Linear}(\mathbf{x_1}, \mathbf{x_2}) = v\mathbf{x_1}^\top
            \mathbf{x_2}.
        \end{equation*}

    where

    * :math:`v` is a variance parameter.


    .. note::

        To implement this efficiently (when :math:`D < N`), we use a
        :obj:`~linear_operator.operators.RootLinearOperator` during training
        and a :class:`~linear_operator.operators.MatmulLinearOperator` during
        test. These lazy tensors represent matrices of the form :math:`\mathbf
        K = \mathbf X \mathbf X^{\prime \top}`. This makes inference efficient
        because a matrix-vector product :math:`\mathbf K \mathbf v` can be
        computed as :math:`\mathbf K \mathbf v = \mathbf X( \mathbf X^{\prime
        \top} \mathbf v)`, where the base multiply :math:`\mathbf X \mathbf v`
        takes only :math:`\mathcal O(ND)` time and space.

    :param ard_num_dims: Set this if you want a separate variance priors for each weight. (Default: `None`)
    :param variance_prior: Prior over the variance parameter. (Default `None`.)
    :param variance_constraint: Constraint to place on variance parameter. (Default: `Positive`.)
    :param active_dims: List of data dimensions to operate on.
    """

    def __init__(
        self,
        ard_num_dims: int | None = None,
        variance_prior: Prior | None = None,
        variance_constraint: Interval | None = None,
        **kwargs,
    ):
        super().__init__(ard_num_dims=ard_num_dims, **kwargs)
        if variance_constraint is None:
            variance_constraint = Positive()
        self.register_parameter(
            name="raw_variance",
            parameter=torch.nn.Parameter(
                torch.zeros(*self.batch_shape, 1, 1 if ard_num_dims is None else ard_num_dims)
            ),
        )
        if variance_prior is not None:
            if not isinstance(variance_prior, Prior):
                raise TypeError("Expected gpytorch.priors.Prior but got " + type(variance_prior).__name__)
            self.register_prior("variance_prior", variance_prior, lambda m: m.variance, lambda m, v: m._set_variance(v))

        self.register_constraint("raw_variance", variance_constraint)

    @property
    def variance(self) -> Tensor:
        return self.raw_variance_constraint.transform(self.raw_variance)

    @variance.setter
    def variance(self, value: float | Tensor) -> None:
        self._set_variance(value)

    def _set_variance(self, value: float | Tensor) -> None:
        if not torch.is_tensor(value):
            value = torch.as_tensor(value).to(self.raw_variance)
        self.initialize(raw_variance=self.raw_variance_constraint.inverse_transform(value))

    def forward(
        self, x1: Tensor, x2: Tensor, diag: bool = False, last_dim_is_batch: bool | None = False, **params
    ) -> Tensor | LinearOperator:
        x1_ = x1 * self.variance.sqrt()
        if last_dim_is_batch:
            x1_ = x1_.transpose(-1, -2).unsqueeze(-1)

        # Equal values can still have independent gradients in a cross-covariance.
        needs_input_grad = torch.is_grad_enabled() and (x1.requires_grad or x2.requires_grad)
        # Forward-mode tangents remain active even inside torch.no_grad().
        if x1 is x2 or (
            not needs_input_grad
            and x1.size() == x2.size()
            and torch.equal(x1, x2)
            and torch.autograd.forward_ad.unpack_dual(x1).tangent is None
            and torch.autograd.forward_ad.unpack_dual(x2).tangent is None
        ):
            # Use RootLinearOperator when x1 == x2 for efficiency when composing
            # with other kernels
            n, d = x1.shape[-2:]
            prod = RootLinearOperator(x1_) if d >= n else LowRankRootLinearOperator(x1_)

        else:
            x2_ = x2 * self.variance.sqrt()
            if last_dim_is_batch:
                x2_ = x2_.transpose(-1, -2).unsqueeze(-1)

            prod = MatmulLinearOperator(x1_, x2_.transpose(-2, -1))

        if diag:
            return prod.diagonal(dim1=-1, dim2=-2)
        else:
            return prod

    def prediction_strategy(self, train_inputs, train_prior_dist, train_labels, likelihood):
        num_features = train_inputs[0].shape[-1]
        return exact_prediction_strategies.select_prediction_strategy(
            num_features, train_inputs, train_prior_dist, train_labels, likelihood
        )
