#!/usr/bin/env python3

import unittest
from itertools import product

import torch

from gpytorch.kernels import CubicSplineKernel, CubicSplineKernelGrad, RBFKernelGrad
from gpytorch.test.base_kernel_test_case import BaseKernelTestCase

LENGTHSCALES = {1: [0.9], 3: [0.9, 1.3, 1.7]}
FIRST_ORDER_TOLERANCE = {"atol": 1e-8, "rtol": 1e-8}
MIXED_BLOCK_TOLERANCE = {"atol": 1e-6, "rtol": 1e-6}


def make_pair(d, batch_shape=torch.Size([]), *, ard=True, unit_lengthscale=False):
    ard_num_dims = d if ard else None
    spline = CubicSplineKernel(ard_num_dims=ard_num_dims, batch_shape=batch_shape).double()
    grad = CubicSplineKernelGrad(ard_num_dims=ard_num_dims, batch_shape=batch_shape).double()
    lengthscales = LENGTHSCALES[ard_num_dims or 1]
    if unit_lengthscale:
        lengthscales = [1.0] * len(lengthscales)
    lengthscale = torch.tensor(lengthscales, dtype=torch.float64).expand(*batch_shape, 1, len(lengthscales))
    spline.initialize(lengthscale=lengthscale)
    grad.initialize(lengthscale=lengthscale)
    return spline, grad


def support_points(d):
    origin = torch.zeros(1, d, dtype=torch.float64)
    inside = torch.full_like(origin, 0.25)
    outside = inside.clone()
    outside[0, -1] = 2.2
    return origin, inside, outside


def mixed_difference(spline, x1, x2, ea, eb, h):
    return (
        spline(x1 + ea, x2 + eb).to_dense()
        - spline(x1 + ea, x2 - eb).to_dense()
        - spline(x1 - ea, x2 + eb).to_dense()
        + spline(x1 - ea, x2 - eb).to_dense()
    ) / (4 * h * h)


class TestCubicSplineKernelGrad(unittest.TestCase, BaseKernelTestCase):
    def create_kernel_no_ard(self, **kwargs):
        return CubicSplineKernelGrad(**kwargs)

    def create_kernel_ard(self, num_dims, **kwargs):
        return CubicSplineKernelGrad(ard_num_dims=num_dims, **kwargs)

    def assert_matches_finite_differences(self, spline, grad, x1, x2, *, at_knots=False):
        """Use atol = rtol = 1e-8 for first-order blocks and 1e-6 for the mixed block."""
        h1, h2 = 1e-6, 1e-4
        d = x1.size(-1)
        K = grad(x1, x2).to_dense().reshape(x1.size(0), d + 1, x2.size(0), d + 1)
        eye = torch.eye(d, dtype=torch.float64)

        self.assertAllClose(K[:, 0, :, 0], spline(x1, x2).to_dense(), rtol=1e-10, atol=1e-12)
        self.assertGreater(K[:, 1:, :, 1:].abs().max().item(), 0.1)

        for a in range(d):
            e = h1 * eye[a]
            fd_dx1 = (spline(x1 + e, x2).to_dense() - spline(x1 - e, x2).to_dense()) / (2 * h1)
            fd_dx2 = (spline(x1, x2 + e).to_dense() - spline(x1, x2 - e).to_dense()) / (2 * h1)
            self.assertAllClose(K[:, a + 1, :, 0], fd_dx1, **FIRST_ORDER_TOLERANCE)
            self.assertAllClose(K[:, 0, :, a + 1], fd_dx2, **FIRST_ORDER_TOLERANCE)

        for a, b in product(range(d), repeat=2):
            ea, eb = h2 * eye[a], h2 * eye[b]
            fd_mixed = mixed_difference(spline, x1, x2, ea, eb, h2)
            if at_knots:
                fd_half = mixed_difference(spline, x1, x2, ea / 2, eb / 2, h2 / 2)
                fd_mixed = 2 * fd_half - fd_mixed
            self.assertAllClose(K[:, a + 1, :, b + 1], fd_mixed, **MIXED_BLOCK_TOLERANCE)

    def test_derivative_blocks_match_finite_differences(self):
        torch.manual_seed(0)
        for d in (1, 3):
            origin, inside, outside = support_points(d)
            x1 = torch.cat((origin, torch.rand(5, d, dtype=torch.float64) * 1.4))
            x2 = torch.cat((inside, outside, torch.rand(4, d, dtype=torch.float64) * 1.4))
            for ard in (True, False):
                with self.subTest(d=d, ard=ard):
                    spline, grad = make_pair(d, ard=ard)
                    self.assert_matches_finite_differences(spline, grad, x1, x2)

    def test_derivative_blocks_match_finite_differences_at_knots(self):
        """Extrapolate the mixed stencil to cancel its O(h) error at the C² knots."""
        for d, ard in product((1, 3), (True, False)):
            with self.subTest(d=d, ard=ard):
                spline, grad = make_pair(d, ard=ard, unit_lengthscale=True)
                x1 = torch.zeros(1, d, dtype=torch.float64)
                points = [[0.5], [1.0]] if d == 1 else [[0.5, 0.125, 0.25], [0.125, 1.0, 0.25], [0.5, 1.0, 0.25]]
                x2 = torch.tensor(points, dtype=torch.float64)
                self.assertTrue(torch.all(spline.lengthscale == 1.0))
                self.assert_matches_finite_differences(spline, grad, x1, x2, at_knots=True)

    def test_joint_covariance_symmetric_and_psd(self):
        torch.manual_seed(1)
        for d in (1, 3):
            x = torch.cat((*support_points(d), torch.rand(8, d, dtype=torch.float64) * 1.2))
            for ard in (True, False):
                with self.subTest(d=d, ard=ard):
                    _, grad = make_pair(d, ard=ard)
                    K = grad(x).to_dense()
                    size = x.size(0) * (d + 1)
                    self.assertEqual(K.shape, torch.Size([size, size]))
                    self.assertAllClose(K, K.transpose(-1, -2), rtol=0, atol=1e-12)
                    eigenvalues = torch.linalg.eigvalsh(K)
                    self.assertGreaterEqual(eigenvalues[0].item(), -1e-8 * eigenvalues[-1].item())

    def test_autograd_finite_at_x1_equals_x2(self):
        torch.manual_seed(2)
        for d in (1, 3):
            x = torch.rand(6, d, dtype=torch.float64) * 1.2
            for ard, diag in product((True, False), repeat=2):
                with self.subTest(d=d, ard=ard, diag=diag):
                    _, grad = make_pair(d, ard=ard)
                    x1 = x.clone().requires_grad_(True)
                    x2 = x.clone().requires_grad_(True)
                    grad(x1, x2, diag=diag).to_dense().sum().backward()
                    self.assertTrue(torch.isfinite(x1.grad).all())
                    self.assertTrue(torch.isfinite(x2.grad).all())
                    self.assertTrue(torch.isfinite(grad.raw_lengthscale.grad).all())

    def test_diag_matches_full_covariance_diagonal(self):
        torch.manual_seed(3)
        for d in (1, 3):
            x = torch.cat((*support_points(d), torch.rand(6, d, dtype=torch.float64) * 1.2))
            for ard in (True, False):
                with self.subTest(d=d, ard=ard):
                    _, grad = make_pair(d, ard=ard)
                    self.assertAllClose(grad(x, diag=True), grad(x).to_dense().diagonal(), rtol=1e-10, atol=1e-12)

    def test_shapes_match_rbf_kernel_grad(self):
        d = 3
        for batch_shape in (torch.Size([]), torch.Size([2])):
            _, grad = make_pair(d, batch_shape)
            rbf = RBFKernelGrad(ard_num_dims=d, batch_shape=batch_shape)
            x1 = torch.randn(*batch_shape, 5, d, dtype=torch.float64)
            x2 = torch.randn(*batch_shape, 4, d, dtype=torch.float64)

            self.assertEqual(grad(x1, x2).to_dense().shape, rbf(x1, x2).to_dense().shape)
            self.assertEqual(grad(x1, diag=True).shape, rbf(x1, diag=True).shape)
            self.assertEqual(
                grad(x1, diag=True, last_dim_is_batch=True).shape, rbf(x1, diag=True, last_dim_is_batch=True).shape
            )

    def test_last_dim_is_batch_full_covariance_raises(self):
        _, grad = make_pair(3)
        x = torch.rand(5, 3, dtype=torch.float64)
        with self.assertRaises(RuntimeError):
            grad(x, x, last_dim_is_batch=True).to_dense()


if __name__ == "__main__":
    unittest.main()
