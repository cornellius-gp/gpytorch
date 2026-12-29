#!/usr/bin/env python3

import unittest

import torch

from gpytorch.distributions import MultivariateNormal
from gpytorch.likelihoods import (
    BernoulliLikelihood,
    BetaLikelihood,
    LaplaceLikelihood,
    NegativeBinomialLikelihood,
    PoissonLikelihood,
    StudentTLikelihood,
)
from gpytorch.test.base_test_case import BaseTestCase


class TestOneDimensionalLikelihood(BaseTestCase, unittest.TestCase):
    seed = 0

    def test_broadcast_observations(self):
        # The observations have more batch dimensions than the function distribution
        # The size 20 is the number of quadrature sites, which must not be confused with a batch dimension
        function_dist = MultivariateNormal(torch.randn(3, 5), torch.eye(5).expand(3, 5, 5))
        for likelihood, create_targets in (
            (BernoulliLikelihood(), lambda *shape: torch.randint(2, shape).float()),
            (BetaLikelihood(), lambda *shape: torch.rand(shape).clamp(0.1, 0.9)),
            (LaplaceLikelihood(batch_shape=torch.Size([3])), torch.randn),
            (NegativeBinomialLikelihood(), lambda *shape: torch.randint(5, shape).float()),
            (PoissonLikelihood(), lambda *shape: torch.randint(5, shape).float()),
            (StudentTLikelihood(batch_shape=torch.Size([3])), torch.randn),
        ):
            for batch_shape in ([4, 3], [20, 3], [2, 4, 3], [4, 1]):
                target = create_targets(*batch_shape, 5)
                for name in ("expected_log_prob", "log_marginal"):
                    with self.subTest(likelihood=type(likelihood).__name__, batch_shape=batch_shape, method=name):
                        method = getattr(likelihood, name)
                        res = method(target, function_dist)
                        expected = torch.stack([method(t.expand(3, 5), function_dist) for t in target.flatten(0, -3)])
                        self.assertEqual(res.shape, torch.Size([*batch_shape[:-1], 3, 5]))
                        self.assertAllClose(res, expected.view_as(res))


if __name__ == "__main__":
    unittest.main()
