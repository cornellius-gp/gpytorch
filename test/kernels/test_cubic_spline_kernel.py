#!/usr/bin/env python3

import unittest

import torch

from gpytorch.kernels import CubicSplineKernel, ScaleKernel
from gpytorch.test.base_kernel_test_case import BaseKernelTestCase


def reference_spline(r):
    if r < 0.5:
        return 1 - 6 * r**2 + 6 * r**3
    if r < 1:
        return 2 * (1 - r) ** 3
    return 0.0


def reference_covar(x1, x2, lengthscale):
    out = []
    for a in x1.tolist():
        row = []
        for b in x2.tolist():
            value = 1.0
            for ak, bk, lk in zip(a, b, lengthscale):
                value *= reference_spline(abs(ak - bk) / lk)
            row.append(value)
        out.append(row)
    return torch.tensor(out, dtype=torch.float64)


class TestCubicSplineKernel(unittest.TestCase, BaseKernelTestCase):
    def create_kernel_no_ard(self, **kwargs):
        return CubicSplineKernel(**kwargs)

    def create_kernel_ard(self, num_dims, **kwargs):
        return CubicSplineKernel(ard_num_dims=num_dims, **kwargs)

    def test_computes_cubic_spline_kernel_1d(self):
        torch.manual_seed(0)
        kernel = CubicSplineKernel().double()
        kernel.initialize(lengthscale=0.9)
        x = torch.rand(6, 1, dtype=torch.float64) * 2
        y = torch.rand(5, 1, dtype=torch.float64) * 2
        expected = reference_covar(x, y, kernel.lengthscale.view(-1).tolist())
        self.assertAllClose(kernel(x, y).to_dense(), expected, rtol=1e-10, atol=1e-10)

    def test_computes_cubic_spline_kernel_product_ard(self):
        torch.manual_seed(0)
        for d in (2, 3):
            lengthscale = torch.linspace(0.8, 1.6, d, dtype=torch.float64)
            kernel = CubicSplineKernel(ard_num_dims=d).double()
            kernel.initialize(lengthscale=lengthscale.unsqueeze(0))
            x = torch.rand(6, d, dtype=torch.float64) * 2
            y = torch.rand(5, d, dtype=torch.float64) * 2
            expected = reference_covar(x, y, kernel.lengthscale.view(-1).tolist())
            self.assertAllClose(kernel(x, y).to_dense(), expected, rtol=1e-10, atol=1e-10)

    def test_computes_cubic_spline_kernel_product_no_ard(self):
        torch.manual_seed(7)
        d = 3
        kernel = CubicSplineKernel().double()
        kernel.initialize(lengthscale=1.5)
        x1 = torch.rand(8, d, dtype=torch.float64) * 1.6
        x2 = torch.rand(8, d, dtype=torch.float64) * 1.6
        expected = reference_covar(x1, x2, [1.5, 1.5, 1.5])
        self.assertGreater((expected > 0).double().mean().item(), 0.5)
        self.assertAllClose(kernel(x1, x2).to_dense(), expected, rtol=1e-10, atol=1e-10)
        self.assertAllClose(kernel(x1, x2, diag=True), expected.diagonal(), rtol=1e-10, atol=1e-10)

    def test_last_dim_is_batch_batch_shape_no_ard_values(self):
        torch.manual_seed(8)
        batch_lengthscales = [1.2, 0.9]
        kernel = CubicSplineKernel(batch_shape=torch.Size([2])).double()
        kernel.initialize(lengthscale=torch.tensor([[[1.2]], [[0.9]]], dtype=torch.float64))
        x1 = torch.rand(2, 8, 3, dtype=torch.float64)
        x2 = torch.rand(2, 8, 3, dtype=torch.float64)
        expected = torch.tensor(
            [
                [
                    [
                        [reference_spline(abs(a - b) / lengthscale) for b in x2[batch, :, k].tolist()]
                        for a in x1[batch, :, k].tolist()
                    ]
                    for k in range(3)
                ]
                for batch, lengthscale in enumerate(batch_lengthscales)
            ],
            dtype=torch.float64,
        )
        expected_diag = torch.tensor(
            [
                [
                    [
                        reference_spline(abs(a - b) / lengthscale)
                        for a, b in zip(x1[batch, :, k].tolist(), x2[batch, :, k].tolist())
                    ]
                    for k in range(3)
                ]
                for batch, lengthscale in enumerate(batch_lengthscales)
            ],
            dtype=torch.float64,
        )

        res = kernel(x1, x2, last_dim_is_batch=True).to_dense()
        self.assertEqual(res.shape, torch.Size([2, 3, 8, 8]))
        self.assertAllClose(res, expected, rtol=1e-10, atol=1e-10)

        res_diag = kernel(x1, x2, diag=True, last_dim_is_batch=True)
        self.assertEqual(res_diag.shape, torch.Size([2, 3, 8]))
        self.assertAllClose(res_diag, expected_diag, rtol=1e-10, atol=1e-10)

    def test_last_dim_is_batch_batch_shape_ard_values(self):
        torch.manual_seed(9)
        batch_lengthscales = [[0.9, 1.3, 1.7], [1.1, 0.8, 2.0]]
        kernel = CubicSplineKernel(ard_num_dims=3, batch_shape=torch.Size([2])).double()
        kernel.initialize(lengthscale=torch.tensor([[[0.9, 1.3, 1.7]], [[1.1, 0.8, 2.0]]], dtype=torch.float64))
        x1 = torch.rand(2, 8, 3, dtype=torch.float64) * 1.2
        x2 = torch.rand(2, 8, 3, dtype=torch.float64) * 1.2
        self.assertFalse(torch.equal(x1, x2))
        expected = torch.tensor(
            [
                [
                    [
                        [reference_spline(abs(a - b) / lengthscales[k]) for b in x2[batch, :, k].tolist()]
                        for a in x1[batch, :, k].tolist()
                    ]
                    for k in range(3)
                ]
                for batch, lengthscales in enumerate(batch_lengthscales)
            ],
            dtype=torch.float64,
        )
        expected_diag = torch.tensor(
            [
                [
                    [
                        reference_spline(abs(a - b) / lengthscales[k])
                        for a, b in zip(x1[batch, :, k].tolist(), x2[batch, :, k].tolist())
                    ]
                    for k in range(3)
                ]
                for batch, lengthscales in enumerate(batch_lengthscales)
            ],
            dtype=torch.float64,
        )
        self.assertGreater((expected > 0).double().mean().item(), 0.5)
        self.assertGreater((expected_diag > 0).double().mean().item(), 0.5)

        res = kernel(x1, x2, last_dim_is_batch=True).to_dense()
        self.assertEqual(res.shape, torch.Size([2, 3, 8, 8]))
        self.assertAllClose(res, expected, rtol=1e-10, atol=1e-10)

        res_diag = kernel(x1, x2, diag=True, last_dim_is_batch=True)
        self.assertEqual(res_diag.shape, torch.Size([2, 3, 8]))
        self.assertAllClose(res_diag, expected_diag, rtol=1e-10, atol=1e-10)

    def test_diag_and_last_dim_is_batch_values(self):
        torch.manual_seed(1)
        d = 3
        kernel = CubicSplineKernel(ard_num_dims=d).double()
        kernel.initialize(lengthscale=torch.tensor([[0.7, 1.1, 1.5]], dtype=torch.float64))
        lengthscale = kernel.lengthscale.view(-1).tolist()
        x = torch.rand(6, d, dtype=torch.float64) * 2
        y = torch.rand(6, d, dtype=torch.float64) * 2

        self.assertAllClose(kernel(x, diag=True), torch.ones(6, dtype=torch.float64), rtol=1e-10, atol=1e-10)

        expected_per_dim = torch.stack(
            [reference_covar(x[:, k : k + 1], y[:, k : k + 1], [lengthscale[k]]) for k in range(d)]
        )
        res = kernel(x, y, last_dim_is_batch=True).to_dense()
        self.assertEqual(res.shape, torch.Size([d, 6, 6]))
        self.assertAllClose(res, expected_per_dim, rtol=1e-10, atol=1e-10)

        res_diag = kernel(x, x, diag=True, last_dim_is_batch=True)
        self.assertEqual(res_diag.shape, torch.Size([d, 6]))
        self.assertAllClose(res_diag, torch.ones(d, 6, dtype=torch.float64), rtol=1e-10, atol=1e-10)

    def test_diag_product_over_dimensions_off_diagonal(self):
        torch.manual_seed(4)
        d = 3
        kernel = CubicSplineKernel(ard_num_dims=d).double()
        kernel.initialize(lengthscale=torch.tensor([[0.9, 1.3, 1.7]], dtype=torch.float64))
        lengthscale = kernel.lengthscale.view(-1).tolist()
        x1 = torch.rand(8, d, dtype=torch.float64) * 0.8
        x2 = torch.rand(8, d, dtype=torch.float64) * 0.8
        expected = reference_covar(x1, x2, lengthscale).diagonal()
        self.assertTrue((expected > 0).all())
        self.assertAllClose(kernel(x1, x2, diag=True), expected, rtol=1e-10, atol=1e-10)

    def test_diag_last_dim_is_batch_values_off_diagonal(self):
        torch.manual_seed(5)
        d = 3
        kernel = CubicSplineKernel(ard_num_dims=d).double()
        kernel.initialize(lengthscale=torch.tensor([[0.7, 1.1, 1.5]], dtype=torch.float64))
        lengthscale = kernel.lengthscale.view(-1).tolist()
        x1 = torch.rand(6, d, dtype=torch.float64) * 2
        x2 = torch.rand(6, d, dtype=torch.float64) * 2
        expected = torch.tensor(
            [
                [reference_spline(abs(a - b) / lengthscale[k]) for a, b in zip(x1[:, k].tolist(), x2[:, k].tolist())]
                for k in range(d)
            ],
            dtype=torch.float64,
        )
        res = kernel(x1, x2, diag=True, last_dim_is_batch=True)
        self.assertEqual(res.shape, torch.Size([d, 6]))
        self.assertAllClose(res, expected, rtol=1e-10, atol=1e-10)

    def test_batch_lengthscale_values(self):
        torch.manual_seed(6)
        kernel = CubicSplineKernel(ard_num_dims=3, batch_shape=torch.Size([2])).double()
        kernel.initialize(lengthscale=torch.tensor([[[0.9, 1.3, 1.7]], [[1.1, 0.8, 2.0]]], dtype=torch.float64))
        x1 = torch.rand(2, 8, 3, dtype=torch.float64) * 1.2
        x2 = torch.rand(2, 8, 3, dtype=torch.float64) * 1.2
        expected = torch.stack(
            [reference_covar(x1[b], x2[b], kernel.lengthscale[b].view(-1).tolist()) for b in range(2)]
        )

        res = kernel(x1, x2).to_dense()
        self.assertEqual(res.shape, torch.Size([2, 8, 8]))
        self.assertAllClose(res, expected, rtol=1e-10, atol=1e-10)

        res_diag = kernel(x1, x2, diag=True)
        self.assertEqual(res_diag.shape, torch.Size([2, 8]))
        self.assertAllClose(res_diag, expected.diagonal(dim1=-2, dim2=-1), rtol=1e-10, atol=1e-10)

    def test_batch_shape_no_ard_values(self):
        torch.manual_seed(10)
        batch_lengthscales = [1.2, 0.7]
        kernel = CubicSplineKernel(batch_shape=torch.Size([2])).double()
        kernel.initialize(lengthscale=torch.tensor([[[1.2]], [[0.7]]], dtype=torch.float64))
        x1 = torch.rand(2, 8, 3, dtype=torch.float64) * 0.8
        x2 = torch.rand(2, 8, 3, dtype=torch.float64) * 0.8
        expected = torch.stack(
            [reference_covar(x1[b], x2[b], [lengthscale] * 3) for b, lengthscale in enumerate(batch_lengthscales)]
        )
        self.assertGreater((expected > 0).double().mean().item(), 0.5)

        res = kernel(x1, x2).to_dense()
        self.assertEqual(res.shape, torch.Size([2, 8, 8]))
        self.assertAllClose(res, expected, rtol=1e-10, atol=1e-10)

        res_diag = kernel(x1, x2, diag=True)
        self.assertEqual(res_diag.shape, torch.Size([2, 8]))
        self.assertAllClose(res_diag, expected.diagonal(dim1=-2, dim2=-1), rtol=1e-10, atol=1e-10)

    def _check_active_dims_values(self, kernel, columns, lengthscale, seed, scale):
        torch.manual_seed(seed)
        x1 = torch.rand(8, 4, dtype=torch.float64) * scale
        x2 = torch.rand(8, 4, dtype=torch.float64) * scale
        active = x1[:, columns]
        expected = reference_covar(active, active, lengthscale)
        self.assertGreater((expected > 0).double().mean().item(), 0.5)

        res = kernel(x1).to_dense()
        self.assertEqual(res.shape, torch.Size([8, 8]))
        self.assertAllClose(res, expected, rtol=1e-10, atol=1e-10)

        expected_diag = reference_covar(x1[:, columns], x2[:, columns], lengthscale).diagonal()
        self.assertTrue(((expected_diag > 0) & (expected_diag < 1)).any())
        res_diag = kernel(x1, x2, diag=True)
        self.assertEqual(res_diag.shape, torch.Size([8]))
        self.assertAllClose(res_diag, expected_diag, rtol=1e-10, atol=1e-10)

        expected_per_dim = torch.stack(
            [reference_covar(active[:, k : k + 1], active[:, k : k + 1], [lengthscale[k]]) for k in range(2)]
        )
        res_per_dim = kernel(x1, last_dim_is_batch=True).to_dense()
        self.assertEqual(res_per_dim.shape, torch.Size([2, 8, 8]))
        self.assertAllClose(res_per_dim, expected_per_dim, rtol=1e-10, atol=1e-10)

    def test_active_dims_no_ard_values(self):
        kernel = CubicSplineKernel(active_dims=[0, 2]).double()
        kernel.initialize(lengthscale=1.5)
        self._check_active_dims_values(kernel, [0, 2], [1.5, 1.5], seed=11, scale=1.6)

    def test_active_dims_ard_values(self):
        kernel = CubicSplineKernel(ard_num_dims=2, active_dims=[1, 3]).double()
        kernel.initialize(lengthscale=torch.tensor([[0.9, 1.7]], dtype=torch.float64))
        self._check_active_dims_values(kernel, [1, 3], [0.9, 1.7], seed=12, scale=1.2)

    def test_one_at_zero_distance_and_zero_beyond_cutoff(self):
        kernel = CubicSplineKernel(ard_num_dims=2).double()
        kernel.initialize(lengthscale=torch.tensor([[0.5, 2.0]], dtype=torch.float64))
        x = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
        self.assertEqual(kernel(x, x).to_dense().item(), 1.0)

        # |x - y| equals the cutoff 0.5 in dimension 0, so the kernel is exactly zero.
        y = torch.tensor([[1.5, 1.2]], dtype=torch.float64)
        self.assertEqual(kernel(x, y).to_dense().item(), 0.0)
        self.assertEqual(kernel(x, y, diag=True).item(), 0.0)

        # Beyond the cutoff in dimension 0, the other dimension is irrelevant.
        y = torch.tensor([[0.0, 1.1]], dtype=torch.float64)
        self.assertEqual(kernel(x, y).to_dense().item(), 0.0)

    def test_spline_is_c2_at_knots(self):
        kernel = CubicSplineKernel().double()
        kernel.initialize(lengthscale=1.0)
        origin = torch.zeros(1, 1, dtype=torch.float64)
        h = 1e-6

        def value_and_derivatives(r):
            x2 = torch.tensor([[r]], dtype=torch.float64, requires_grad=True)
            value = kernel(origin, x2, diag=True)
            d1 = torch.autograd.grad(value.sum(), x2, create_graph=True)[0]
            d2 = torch.autograd.grad(d1.sum(), x2)[0]
            return torch.stack([value.sum(), d1.sum(), d2.sum()]).detach()

        for knot in (0.5, 1.0):
            left = value_and_derivatives(knot - h)
            right = value_and_derivatives(knot + h)
            self.assertLess((left - right).abs().max().item(), 1e-4, msg=f"knot {knot}")

    def test_positive_semidefinite(self):
        torch.manual_seed(2)
        for d in (1, 3, 10):
            with self.subTest(d=d):
                kernel = CubicSplineKernel(ard_num_dims=d).double()
                lengthscale = 3.0 if d == 10 else 1.5
                kernel.initialize(lengthscale=torch.full((1, d), lengthscale, dtype=torch.float64))
                x = torch.rand(60, d, dtype=torch.float64) * 2
                gram = kernel(x).to_dense()
                if d == 10:
                    r = (x.unsqueeze(-2) - x.unsqueeze(-3)).abs() / lengthscale
                    self.assertTrue((r >= 0.5).any())
                    max_off_diagonal_row_sum = (gram.abs().sum(dim=-1) - gram.diagonal().abs()).max().item()
                    self.assertGreater(max_off_diagonal_row_sum, 1.0)
                eigs = torch.linalg.eigvalsh(gram)
                self.assertGreaterEqual(eigs.min().item(), -1e-8 * eigs.max().item())

    def test_positive_semidefinite_one_varying_dimension_d10(self):
        torch.manual_seed(5)
        kernel = CubicSplineKernel(ard_num_dims=10).double()
        kernel.initialize(lengthscale=torch.ones(1, 10, dtype=torch.float64))
        x = torch.zeros(60, 10, dtype=torch.float64)
        x[:, 0] = torch.rand(60, dtype=torch.float64) * 1.5
        gram = kernel(x).to_dense()
        self.assertAllClose(gram, reference_covar(x, x, [1.0] * 10), rtol=1e-10, atol=1e-10)
        eigs = torch.linalg.eigvalsh(gram)
        self.assertGreaterEqual(eigs.min().item(), -1e-8 * eigs.max().item())

    def test_gradients_finite_at_zero_distance(self):
        torch.manual_seed(3)
        d = 3
        kernel = CubicSplineKernel(ard_num_dims=d)
        x = torch.rand(4, d)
        calls = [
            lambda x1, x2: kernel(x1, x2).to_dense(),
            lambda x1, x2: kernel(x1, x2, diag=True),
            lambda x1, x2: kernel(x1, x2, last_dim_is_batch=True).to_dense(),
        ]

        for call in calls:
            x1 = x.clone().requires_grad_(True)
            x2 = x.clone().requires_grad_(True)
            kernel.zero_grad()
            call(x1, x2).sum().backward()
            self.assertTrue(torch.isfinite(x1.grad).all())
            self.assertTrue(torch.isfinite(x2.grad).all())
            self.assertTrue(torch.isfinite(kernel.raw_lengthscale.grad).all())

    def test_shapes_batch_diag_last_dim_is_batch_and_scale(self):
        n, d = 7, 3
        kernel = CubicSplineKernel(ard_num_dims=d, batch_shape=torch.Size([2]))
        x = torch.rand(2, n, d)

        self.assertEqual(kernel(x).to_dense().shape, torch.Size([2, n, n]))
        self.assertEqual(kernel(x, diag=True).shape, torch.Size([2, n]))
        self.assertEqual(kernel(x, last_dim_is_batch=True).to_dense().shape, torch.Size([2, d, n, n]))
        self.assertEqual(kernel(x, diag=True, last_dim_is_batch=True).shape, torch.Size([2, d, n]))

        scaled = ScaleKernel(CubicSplineKernel(ard_num_dims=d, batch_shape=torch.Size([2])))
        self.assertEqual(scaled(x).to_dense().shape, torch.Size([2, n, n]))
        self.assertEqual(scaled(x, diag=True).shape, torch.Size([2, n]))


if __name__ == "__main__":
    unittest.main()
