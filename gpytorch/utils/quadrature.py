#!/usr/bin/env python3

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor
from torch.distributions import Distribution
from torch.nn import Module

from .. import settings


def _pad_with_singletons(obj: torch.Tensor, num_singletons_before: int = 0, num_singletons_after: int = 0):
    """
    Pad obj with singleton dimensions on the left and right

    Example:
        >>> x = torch.randn(10, 5)
        >>> _pad_width_singletons(x, 2, 3).shape
        >>> # [1, 1, 10, 5, 1, 1, 1]
    """
    new_shape = [1] * num_singletons_before + list(obj.shape) + [1] * num_singletons_after
    return obj.view(*new_shape)


class GaussHermiteQuadrature1D(Module):
    """
    Implements Gauss-Hermite quadrature for integrating a function with respect to several 1D Gaussian distributions
    in batch mode. Within GPyTorch, this is useful primarily for computing expected log likelihoods for variational
    inference.

    This is implemented as a Module because Gauss-Hermite quadrature has a set of locations and weights that it
    should initialize one time, but that should obey parent calls to .cuda(), .double() etc.
    """

    def __init__(self, num_locs=None):
        super().__init__()
        if num_locs is None:
            num_locs = settings.num_gauss_hermite_locs.value()
        self.num_locs = num_locs

        locations, weights = self._locs_and_weights(num_locs)

        self.locations = locations
        self.weights = weights.to(locations)
        # Take the log before casting. Small but nonzero tail weights can round to zero.
        self.register_buffer("_log_weights", weights.log().to(locations), persistent=False)

    def _apply(self, fn):
        self.locations = fn(self.locations)
        self.weights = fn(self.weights)
        return super()._apply(fn)

    def _locs_and_weights(self, num_locs):
        """
        Get locations and weights for Gauss-Hermite quadrature. Note that this is **not** intended to be used
        externally, because it directly creates tensors with no knowledge of a device or dtype to cast to.

        Instead, create a GaussHermiteQuadrature1D object and get the locations and weights from buffers.
        """
        locations, weights = np.polynomial.hermite.hermgauss(num_locs)
        locations = torch.Tensor(locations)
        weights = torch.from_numpy(weights)
        return locations, weights

    def forward(
        self, func: Callable[[Tensor], Tensor], gaussian_dists: Distribution, *, log_space: bool = False
    ) -> Tensor:
        """Integrate a function against each univariate Gaussian marginal.

        :param func: Function evaluated at the quadrature nodes.
        :param gaussian_dists: A normal or multivariate normal distribution. Only the means and
            marginal variances are used.
        :param log_space: If True, ``func`` supplies log values and the result is ``log E[exp(func(X))]``.
            Otherwise the result is ``E[func(X)]``.
        :return: One integral or log integral per marginal.
        """
        means = gaussian_dists.mean
        variances = gaussian_dists.variance

        locations = _pad_with_singletons(self.locations, num_singletons_before=0, num_singletons_after=means.dim())

        shifted_locs = torch.sqrt(2.0 * variances) * locations + means
        values = func(shifted_locs)
        weights = self.weights
        if log_space:
            # Older serialized modules only store weights in probability space.
            weights = self._log_weights if hasattr(self, "_log_weights") else weights.log()
        weights = _pad_with_singletons(weights, num_singletons_after=values.dim() - 1)

        dims = tuple(range(self.locations.dim()))
        if log_space:
            # Center before adding log weights so a large common offset cannot round them away.
            offset = values.detach().amax(dim=dims)
            # A zero-mass integral is -inf. Keep its gradient out of other batch entries.
            centered = (values - offset).masked_fill(offset.isinf(), 0.0)
            log_sum = torch.logsumexp(centered + weights, dim=dims)
            return offset + (log_sum - 0.5 * math.log(math.pi))

        res = (1 / math.sqrt(math.pi)) * (values * weights)
        return res.sum(dim=dims)
