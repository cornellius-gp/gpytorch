#!/usr/bin/env python3

import os
import random
import unittest

import torch
from linear_operator.operators import DiagLinearOperator

from gpytorch.distributions import MultivariateNormal
from gpytorch.test.utils import least_used_cuda_device
from gpytorch.utils.quadrature import GaussHermiteQuadrature1D


class TestQuadrature(unittest.TestCase):
    def setUp(self):
        if os.getenv("UNLOCK_SEED") is None or os.getenv("UNLOCK_SEED").lower() == "false":
            self.rng_state = torch.get_rng_state()
            torch.manual_seed(1)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(1)
            random.seed(1)

    def tearDown(self):
        if hasattr(self, "rng_state"):
            torch.set_rng_state(self.rng_state)

    def test_log_integral_with_zero_mass_and_large_offset(self) -> None:
        scale = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
        dist = torch.distributions.Normal(torch.zeros(2, dtype=torch.float32), 1.0)
        quadrature = GaussHermiteQuadrature1D().float()

        def log_func(x: torch.Tensor) -> torch.Tensor:
            return scale * x.square() + x.new_tensor([-torch.inf, -1e8])

        result = quadrature(log_func, dist, log_space=True)
        self.assertTrue(result[0].isneginf())
        torch.testing.assert_close(result[1], scale.new_tensor(-1e8))
        # At zero scale the derivative is E[X^2] = 1, independent of the additive offset.
        # The zero-mass entry must not contaminate the gradient of the shared scale.
        torch.testing.assert_close(torch.autograd.grad(result[1], scale)[0], torch.ones_like(scale))

    def test_log_integral_with_small_weights(self) -> None:
        quadrature = GaussHermiteQuadrature1D().float()
        dist = torch.distributions.Normal(0.0, 1.0)

        # Only the outer nodes contribute. Their weights round to zero in float16.
        expected = quadrature(lambda x: (x > 6).float(), dist).log()
        actual = quadrature.half()(lambda x: (x > 6).float().log(), dist, log_space=True)
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=0.0)

    def test_gauss_hermite_quadrature_1D_normal_nonbatch(self, cuda=False):
        func = lambda x: torch.sin(x)

        means = torch.randn(10)
        variances = torch.randn(10).abs()
        quadrature = GaussHermiteQuadrature1D()

        if cuda:
            means = means.cuda()
            variances = variances.cuda()
            quadrature = quadrature.cuda()

        dist = torch.distributions.Normal(means, variances.sqrt())

        # Use quadrature
        results = quadrature(func, dist)

        # Use Monte-Carlo
        samples = dist.rsample(torch.Size([20000]))
        actual = func(samples).mean(0)

        self.assertLess(torch.mean(torch.abs(actual - results)), 0.1)

    def test_gauss_hermite_quadrature_1D_normal_nonbatch_cuda(self):
        if torch.cuda.is_available():
            with least_used_cuda_device():
                self.test_gauss_hermite_quadrature_1D_normal_nonbatch(cuda=True)

    def test_gauss_hermite_quadrature_1D_normal_batch(self, cuda=False):
        func = lambda x: torch.sin(x)

        means = torch.randn(3, 10)
        variances = torch.randn(3, 10).abs()
        quadrature = GaussHermiteQuadrature1D()

        if cuda:
            means = means.cuda()
            variances = variances.cuda()
            quadrature = quadrature.cuda()

        dist = torch.distributions.Normal(means, variances.sqrt())

        # Use quadrature
        results = quadrature(func, dist)

        # Use Monte-Carlo
        samples = dist.rsample(torch.Size([20000]))
        actual = func(samples).mean(0)

        self.assertLess(torch.mean(torch.abs(actual - results)), 0.1)

    def test_gauss_hermite_quadrature_1D_normal_batch_cuda(self):
        if torch.cuda.is_available():
            with least_used_cuda_device():
                self.test_gauss_hermite_quadrature_1D_normal_nonbatch(cuda=True)

    def test_gauss_hermite_quadrature_1D_mvn_nonbatch(self, cuda=False):
        func = lambda x: torch.sin(x)

        means = torch.randn(10)
        variances = torch.randn(10).abs()

        quadrature = GaussHermiteQuadrature1D()

        if cuda:
            means = means.cuda()
            variances = variances.cuda()
            quadrature = quadrature.cuda()

        dist = MultivariateNormal(means, DiagLinearOperator(variances.sqrt()))

        # Use quadrature
        results = quadrature(func, dist)

        # Use Monte-Carlo
        samples = dist.rsample(torch.Size([20000]))
        actual = func(samples).mean(0)

        self.assertLess(torch.mean(torch.abs(actual - results)), 0.1)

    def test_gauss_hermite_quadrature_1D_mvn_nonbatch_cuda(self):
        if torch.cuda.is_available():
            with least_used_cuda_device():
                self.test_gauss_hermite_quadrature_1D_normal_nonbatch(cuda=True)

    def test_gauss_hermite_quadrature_1D_mvn_batch(self, cuda=False):
        func = lambda x: torch.sin(x)

        means = torch.randn(3, 10)
        variances = torch.randn(3, 10).abs()
        quadrature = GaussHermiteQuadrature1D()

        if cuda:
            means = means.cuda()
            variances = variances.cuda()
            quadrature = quadrature.cuda()

        dist = MultivariateNormal(means, DiagLinearOperator(variances.sqrt()))

        # Use quadrature
        results = quadrature(func, dist)

        # Use Monte-Carlo
        samples = dist.rsample(torch.Size([20000]))
        actual = func(samples).mean(0)

        self.assertLess(torch.mean(torch.abs(actual - results)), 0.1)

    def test_gauss_hermite_quadrature_1D_mvn_batch_cuda(self):
        if torch.cuda.is_available():
            with least_used_cuda_device():
                self.test_gauss_hermite_quadrature_1D_normal_nonbatch(cuda=True)


if __name__ == "__main__":
    unittest.main()
