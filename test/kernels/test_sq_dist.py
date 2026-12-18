#!/usr/bin/env python3

import unittest

import torch

import gpytorch
from gpytorch.kernels import MaternKernel, RBFKernel
from gpytorch.kernels.kernel import dist, sq_dist


def _dense_inputs(n=1000, d=1):
    # dense, standardized inputs: many pairs are close relative to the data's spread
    torch.manual_seed(0)
    x = torch.rand(n, d, dtype=torch.float64)
    return ((x - x.mean(0)) / x.std(0)).float()


class TestSqDist(unittest.TestCase):
    def test_close_points_float32(self):
        x = _dense_inputs() / 0.05
        ref = sq_dist(x.double(), x.double(), x1_eq_x2=True)
        mask = ref > 0
        res = sq_dist(x, x, x1_eq_x2=True)
        self.assertEqual(res.dtype, torch.float32)
        rel = ((res.double() - ref).abs()[mask] / ref[mask]).max()
        self.assertLess(rel.item(), 1e-4)
        with gpytorch.settings.sq_dist_upcast(False):
            res_fp32 = sq_dist(x, x, x1_eq_x2=True)
        rel_fp32 = ((res_fp32.double() - ref).abs()[mask] / ref[mask]).max()
        self.assertGreater(rel_fp32.item(), 1e-2)

    def test_dist_close_points_float32(self):
        x = _dense_inputs() / 0.05
        x1, x2 = x[:600], x[600:]
        ref = torch.cdist(x1.double(), x2.double(), compute_mode="donot_use_mm_for_euclid_dist")
        rel = ((dist(x1, x2).double() - ref).abs() / ref).max()
        self.assertLess(rel.item(), 1e-4)

    def test_kernels_positive_definite_float32(self):
        x = _dense_inputs()
        for kernel in (RBFKernel(), MaternKernel(nu=2.5)):
            kernel.lengthscale = 0.05
            K = kernel(x).to_dense() + 1e-4 * torch.eye(len(x))
            self.assertEqual(K.dtype, torch.float32)
            self.assertEqual(torch.linalg.cholesky_ex(K).info.item(), 0)

    def test_gradients_float32(self):
        x1 = torch.randn(2, 6, 3, requires_grad=True)
        x2 = torch.randn(1, 4, 3, requires_grad=True)
        g1, g2 = torch.autograd.grad(sq_dist(x1, x2).sum(), (x1, x2))
        x1d, x2d = x1.detach().double().requires_grad_(True), x2.detach().double().requires_grad_(True)
        r1, r2 = torch.autograd.grad(sq_dist(x1d, x2d).sum(), (x1d, x2d))
        self.assertEqual(g1.dtype, torch.float32)
        self.assertTrue(torch.allclose(g1.double(), r1, atol=1e-5))
        self.assertTrue(torch.allclose(g2.double(), r2, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
