#!/usr/bin/env python3

import math
import unittest

import torch

from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import _OneDimensionalLikelihood, LaplaceLikelihood
from gpytorch.test.base_likelihood_test_case import BaseLikelihoodTestCase


class TestLaplaceLikelihood(BaseLikelihoodTestCase, unittest.TestCase):
    seed = 1

    def _create_targets(self, batch_shape=torch.Size([])):
        res = torch.sigmoid(torch.randn(*batch_shape, 5)).float()
        return res

    def create_likelihood(self, **kwargs):
        return LaplaceLikelihood(**kwargs)

    def test_log_marginal_in_tails(self) -> None:
        likelihood = self.create_likelihood().double()
        likelihood.noise = 1.0
        mean = torch.zeros(2, dtype=torch.double, requires_grad=True)
        variance = torch.ones_like(mean, requires_grad=True)
        dist = MultivariateNormal(mean, variance.diag())
        target = torch.tensor([-1000.0, 1000.0], dtype=torch.double)

        # At either tail, the mass beyond the target is negligible. For a standard
        # normal Z, E[exp(+/-Z)] = exp(1/2) gives the unit-scale Laplace marginal.
        actual = likelihood.log_marginal(target, dist)
        expected = -target.abs() + 0.5 - math.log(2.0)
        torch.testing.assert_close(actual, expected)
        grad_mean, grad_var = torch.autograd.grad(actual.sum(), (mean, variance))
        torch.testing.assert_close(grad_mean, target.sign())
        torch.testing.assert_close(grad_var, torch.full_like(variance, 0.5))

    def _test_log_marginal(self, batch_shape):
        likelihood = self.create_likelihood()
        input = self._create_marginal_input(batch_shape)
        target = self._create_targets(batch_shape)
        output = likelihood.log_marginal(target, input)

        self.assertTrue(torch.is_tensor(output))
        self.assertEqual(output.shape, batch_shape + torch.Size([5]))
        default_log_prob = _OneDimensionalLikelihood.log_marginal(likelihood, target, input)
        self.assertAllClose(output.sum(-1), default_log_prob.sum(-1), rtol=0.25, atol=0.1)

    def _test_log_prob(self, batch_shape):
        likelihood = self.create_likelihood()
        input = self._create_marginal_input(batch_shape)
        target = self._create_targets(batch_shape)
        output = likelihood.expected_log_prob(target, input)

        self.assertTrue(torch.is_tensor(output))
        self.assertEqual(output.shape, batch_shape + torch.Size([5]))
        default_log_prob = _OneDimensionalLikelihood.expected_log_prob(likelihood, target, input)
        self.assertAllClose(output.sum(-1), default_log_prob.sum(-1), rtol=0.25, atol=0.1)

    def _test_marginal(self, batch_shape):
        # Likelihood uses the default marginal behavior, no point testing a set of samples against a set of samples.
        pass
