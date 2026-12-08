#!/usr/bin/env python3

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from linear_operator.operators import LinearOperator
from torch import Tensor

from ..distributions import Distribution, MultivariateNormal
from ..module import Module


class _VariationalDistribution(Module, ABC):
    r"""
    Abstract base class for all Variational Distributions.

    :ivar torch.dtype dtype: The dtype of the VariationalDistribution parameters
    :ivar torch.dtype device: The device of the VariationalDistribution parameters
    """

    has_pseudo_point_support: bool = False

    def __init__(self, num_inducing_points: int, batch_shape: torch.Size = torch.Size([]), mean_init_std: float = 1e-3):
        super().__init__()
        self.num_inducing_points = num_inducing_points
        self.batch_shape = batch_shape
        self.mean_init_std = mean_init_std

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def forward(self) -> Distribution:
        r"""
        Constructs and returns the variational distribution

        :rtype: ~gpytorch.distributions.MultivariateNormal
        :return: The distribution :math:`q(\mathbf u)`
        """
        raise NotImplementedError

    def shape(self) -> torch.Size:
        r"""
        Event + batch shape of VariationalDistribution object
        :rtype: torch.Size
        """
        return torch.Size([*self.batch_shape, self.num_inducing_points])

    @abstractmethod
    def initialize_variational_distribution(self, prior_dist: MultivariateNormal) -> None:
        r"""
        Method for initializing the variational distribution, based on the prior distribution.

        :param ~gpytorch.distributions.Distribution prior_dist: The prior distribution :math:`p(\mathbf u)`.
        """
        raise NotImplementedError

    def pseudo_point_moments(self) -> tuple[Tensor, LinearOperator]:
        r"""
        Returns the variational mean and covariance matrix required for pseudo-point calculations.

        :return: A tuple ``(mean, covar)`` where ``mean`` is the variational mean tensor of shape
            ``(*batch_shape, num_inducing_points)`` and ``covar`` is the variational covariance
            :class:`~linear_operator.operators.LinearOperator` of shape
            ``(*batch_shape, num_inducing_points, num_inducing_points)``.
        """
        if not self.has_pseudo_point_support:
            raise NotImplementedError(f"{self.__class__.__name__} does not support pseudo-point calculations.")
        dist = self.forward()
        if not isinstance(dist, MultivariateNormal):
            raise NotImplementedError(
                f"{self.__class__.__name__} does not support pseudo-point calculations because "
                f"{type(dist).__name__} is not a MultivariateNormal."
            )
        return dist.mean, dist.lazy_covariance_matrix

    def __call__(self) -> Distribution:
        return self.forward()
