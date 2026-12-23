from __future__ import annotations

import torch
from torch import Tensor

from .kernel import Kernel


def _cubic_spline(r: Tensor) -> Tensor:
    inner = 1 - 6 * r.square() + 6 * r.pow(3)
    outer = 2 * (1 - r).pow(3)
    return torch.where(r < 0.5, inner, outer).masked_fill(r >= 1, 0.0)


class CubicSplineKernel(Kernel):
    r"""
    Computes a covariance matrix based on the cubic spline correlation kernel
    between inputs :math:`\mathbf{x_1}` and :math:`\mathbf{x_2}`. For each input
    dimension :math:`k`, let :math:`r_k = |x_{1k} - x_{2k}| / \ell_k`, where :math:`\ell_k`
    is the lengthscale, which acts as a cutoff radius. Then

    .. math::

        \begin{align}
            s(r) &= 1 - 6 r^2 + 6 r^3 & 0 \le r < \tfrac{1}{2} \\
            s(r) &= 2 (1 - r)^3 & \tfrac{1}{2} \le r < 1 \\
            s(r) &= 0 & r \ge 1 \\
            K(\mathbf{x_1}, \mathbf{x_2}) &= \prod_k s(r_k)
        \end{align}

    The kernel is exactly zero whenever :math:`|x_{1k} - x_{2k}| \ge \ell_k` for some :math:`k`.
    Each factor is :math:`\tfrac{3}{2} M(2r)`, where :math:`M` is the centred cubic B-spline,
    so the kernel is positive semidefinite in any number of input dimensions.

    .. note:: This kernel does not have an `outputscale` parameter. To add a scaling parameter,
        decorate this kernel with a :class:`gpytorch.kernels.ScaleKernel`.

    :param ard_num_dims: (Default: `None`) Set this if you want a separate lengthscale for each
        input dimension. It should be `d` if x1 is a `... x n x d` matrix.
    :type ard_num_dims: int, optional
    :param batch_shape: (Default: `None`) Set this if you want a separate lengthscale for each
         batch of input data. It should be `torch.Size([b1, b2])` for a `b1 x b2 x n x m` kernel output.
    :type batch_shape: torch.Size, optional
    :param active_dims: (Default: `None`) Set this if you want to
        compute the covariance of only a few input dimensions. The ints
        corresponds to the indices of the dimensions.
    :type active_dims: Tuple(int)
    :param lengthscale_prior: (Default: `None`)
        Set this if you want to apply a prior to the lengthscale parameter.
    :type lengthscale_prior: ~gpytorch.priors.Prior, optional
    :param lengthscale_constraint: (Default: `Positive`) Set this if you want
        to apply a constraint to the lengthscale parameter.
    :type lengthscale_constraint: ~gpytorch.constraints.Positive, optional

    Example:
        >>> x = torch.randn(10, 5)
        >>> # Non-batch option
        >>> covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.CubicSplineKernel())
        >>> # Non-batch: ARD (different lengthscale for each input dimension)
        >>> covar_module = gpytorch.kernels.ScaleKernel(
                            gpytorch.kernels.CubicSplineKernel(ard_num_dims=5)
                            )
        >>> covar = covar_module(x)  # Output: LinearOperator of size (10 x 10)
        >>> batch_x = torch.randn(2, 10, 5)
        >>> # Batch: different lengthscale for each batch
        >>> covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.CubicSplineKernel(batch_shape=torch.Size([2]))
            )
        >>> covar = covar_module(batch_x)  # Output: LinearOperator of size (2 x 10 x 10)
    """

    has_lengthscale = True

    def forward(self, x1: Tensor, x2: Tensor, diag: bool = False, last_dim_is_batch: bool = False, **params) -> Tensor:
        if last_dim_is_batch:
            x1_t = x1.transpose(-1, -2)
            x2_t = x2.transpose(-1, -2)
            lengthscale = self.lengthscale.transpose(-1, -2)
            if diag:
                return _cubic_spline((x1_t - x2_t).abs() / lengthscale)
            return _cubic_spline((x1_t.unsqueeze(-1) - x2_t.unsqueeze(-2)).abs() / lengthscale.unsqueeze(-1))

        if diag:
            r = (x1 - x2).abs() / self.lengthscale
            return _cubic_spline(r).prod(-1)
        r = (x1.unsqueeze(-2) - x2.unsqueeze(-3)).abs() / self.lengthscale.unsqueeze(-2)
        return _cubic_spline(r).prod(-1)
