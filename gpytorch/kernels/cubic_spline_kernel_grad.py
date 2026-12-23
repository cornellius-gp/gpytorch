from __future__ import annotations

import torch
from torch import Tensor

from .cubic_spline_kernel import _cubic_spline, CubicSplineKernel


def _cubic_spline_d1(r: Tensor) -> Tensor:
    inner = -12 * r + 18 * r.square()
    outer = -6 * (1 - r).square()
    return torch.where(r < 0.5, inner, outer).masked_fill(r >= 1, 0.0)


def _cubic_spline_d2(r: Tensor) -> Tensor:
    inner = -12 + 36 * r
    outer = 12 * (1 - r)
    return torch.where(r < 0.5, inner, outer).masked_fill(r >= 1, 0.0)


def _leave_one_out_prod(f: Tensor) -> Tensor:
    # out[..., j] = prod_{k != j} f[..., k], computed without division so zero factors are safe
    ones = torch.ones_like(f[..., :1])
    left = torch.cumprod(torch.cat([ones, f[..., :-1]], dim=-1), dim=-1)
    right = torch.cumprod(torch.cat([f[..., 1:], ones], dim=-1).flip(-1), dim=-1).flip(-1)
    return left * right


class CubicSplineKernelGrad(CubicSplineKernel):
    r"""
    Computes a covariance matrix between the values and first-order partial derivatives of the
    cubic spline correlation kernel :class:`gpytorch.kernels.CubicSplineKernel`. For each input
    dimension :math:`k`, let :math:`\phi_k(t) = s(|t| / \ell_k)` with :math:`t = x_{1k} - x_{2k}`,
    where :math:`\ell_k` is the lengthscale, and

    .. math::

        \begin{align}
            s(r) &= 1 - 6 r^2 + 6 r^3 & 0 \le r < \tfrac{1}{2} \\
            s(r) &= 2 (1 - r)^3 & \tfrac{1}{2} \le r < 1 \\
            s(r) &= 0 & r \ge 1 \\
            K(\mathbf{x_1}, \mathbf{x_2}) &= \prod_k \phi_k(x_{1k} - x_{2k})
        \end{align}

    The output is the joint covariance of the function values and the partial derivatives
    :math:`\partial/\partial x_{1k}` and :math:`\partial/\partial x_{2k}` of :math:`K`, using the
    same block layout as :class:`gpytorch.kernels.RBFKernelGrad`. For each input, the
    :math:`d + 1` rows and columns are ordered as the value followed by the :math:`d` partial
    derivatives, so the output has size :math:`n(d+1) \times m(d+1)`.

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
        >>> covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.CubicSplineKernelGrad())
        >>> covar = covar_module(x)  # Output: LinearOperator of size (60 x 60), where 60 = n * (d + 1)
    """

    def forward(self, x1, x2, diag=False, last_dim_is_batch=False, **params):
        batch_shape = x1.shape[:-2]
        n_batch_dims = len(batch_shape)
        n1, d = x1.shape[-2:]
        n2 = x2.shape[-2]

        if not diag:
            if last_dim_is_batch:
                raise RuntimeError("last_dim_is_batch=True is not supported by CubicSplineKernelGrad")

            t = x1.unsqueeze(-2) - x2.unsqueeze(-3)
            lengthscale = self.lengthscale.unsqueeze(-2)
            r = t.abs() / lengthscale
            phi = _cubic_spline(r)
            dphi = _cubic_spline_d1(r) * torch.sign(t) / lengthscale
            ddphi = _cubic_spline_d2(r) / lengthscale.pow(2)

            # P_{-a} = prod over k != a of phi_k; dK/dx1_a = phi_a' P_{-a}; dK/dx2_b = -phi_b' P_{-b}
            loo = _leave_one_out_prod(phi)
            K_00 = phi.prod(-1)
            d_dx1 = dphi * loo
            d_dx2 = -dphi * loo

            # Q[a, b] = prod over k not in {a, b} of phi_k, and Q[a, a] = P_{-a}
            eye = torch.eye(d, dtype=torch.bool, device=x1.device)
            phi_rows = phi.unsqueeze(-2).expand(*phi.shape[:-1], d, d).masked_fill(eye, 1.0)
            Q = _leave_one_out_prod(phi_rows)
            # d2K/(dx1_a dx2_b) = -phi_a' phi_b' Q[a, b] for a != b, and -phi_a'' P_{-a} for a == b
            hess = torch.where(
                eye,
                -ddphi.unsqueeze(-1) * Q,
                -dphi.unsqueeze(-1) * dphi.unsqueeze(-2) * Q,
            )

            # Block layout: rows are x1 (value, then derivatives), columns are x2 (value, then derivatives)
            nb = n_batch_dims
            K_01 = d_dx2.permute(*range(nb), nb, nb + 2, nb + 1).reshape(*batch_shape, n1, d * n2)
            K_10 = d_dx1.permute(*range(nb), nb + 2, nb, nb + 1).reshape(*batch_shape, d * n1, n2)
            K_11 = hess.permute(*range(nb), nb + 2, nb, nb + 3, nb + 1).reshape(*batch_shape, d * n1, d * n2)
            K = torch.cat(
                [
                    torch.cat([K_00, K_01], dim=-1),
                    torch.cat([K_10, K_11], dim=-1),
                ],
                dim=-2,
            )

            # Symmetrize for stability
            if n1 == n2 and torch.eq(x1, x2).all():
                K = 0.5 * (K.transpose(-1, -2) + K)

            # Apply a perfect shuffle permutation to match the MutiTask ordering
            pi1 = torch.arange(n1 * (d + 1), device=x1.device).view(d + 1, n1).t().reshape(n1 * (d + 1))
            pi2 = torch.arange(n2 * (d + 1), device=x1.device).view(d + 1, n2).t().reshape(n2 * (d + 1))
            K = K[..., pi1, :][..., :, pi2]

            return K

        else:
            if not (n1 == n2 and torch.eq(x1, x2).all()):
                raise RuntimeError("diag=True only works when x1 == x2")

            kernel_diag = super().forward(x1, x2, diag=True)
            # d2K/(dx1_k dx2_k) at x1 == x2 is -phi_k''(0) = 12 / l_k^2
            grad_diag = 12 * torch.ones(*batch_shape, n2, d, device=x1.device, dtype=x1.dtype)
            grad_diag = grad_diag / self.lengthscale.pow(2)
            grad_diag = grad_diag.transpose(-1, -2).reshape(*batch_shape, n2 * d)
            k_diag = torch.cat((kernel_diag, grad_diag), dim=-1)
            pi = torch.arange(n2 * (d + 1), device=x1.device).view(d + 1, n2).t().reshape(n2 * (d + 1))
            return k_diag[..., pi]

    def num_outputs_per_input(self, x1, x2):
        return x1.size(-1) + 1
