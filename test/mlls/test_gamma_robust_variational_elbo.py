#!/usr/bin/env python3

import math
import unittest

import numpy as np
import torch
from linear_operator.operators import DiagLinearOperator

from gpytorch.constraints import GreaterThan
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import GammaRobustVariationalELBO
from gpytorch.models import ApproximateGP
from gpytorch.test.base_test_case import BaseTestCase
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy


class _TestApproximateGP(ApproximateGP):
    def __init__(self, inducing_points: torch.Tensor):
        batch_shape = inducing_points.shape[:-2]
        variational_distribution = CholeskyVariationalDistribution(
            inducing_points.size(-2),
            batch_shape=batch_shape,
        )
        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(variational_strategy)
        self.mean_module = ConstantMean(batch_shape=batch_shape)
        self.covar_module = ScaleKernel(RBFKernel(batch_shape=batch_shape), batch_shape=batch_shape)

    def forward(self, x: torch.Tensor) -> MultivariateNormal:
        return MultivariateNormal(self.mean_module(x), self.covar_module(x))


def _quadrature_gamma_score(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
    noise: torch.Tensor,
    gamma: float,
    num_nodes: int = 64,
) -> torch.Tensor:
    nodes_np, weights_np = np.polynomial.hermite.hermgauss(num_nodes)
    nodes = torch.tensor(nodes_np, dtype=mean.dtype, device=mean.device)
    weights = torch.tensor(weights_np, dtype=mean.dtype, device=mean.device) / math.sqrt(math.pi)

    noise_std = noise.sqrt().unsqueeze(-1)
    f_nodes = mean.unsqueeze(-1) + torch.sqrt(2.0 * variance).unsqueeze(-1) * nodes
    log_p_y = torch.distributions.Normal(f_nodes, noise_std).log_prob(target.unsqueeze(-1))
    expected_tempered = (weights * torch.exp((gamma - 1.0) * log_p_y)).sum(-1)

    z_nodes = math.sqrt(2.0) * noise_std * nodes
    log_p_z = torch.distributions.Normal(torch.zeros_like(noise_std), noise_std).log_prob(z_nodes)
    integral_p_gamma = (weights * torch.exp((gamma - 1.0) * log_p_z)).sum(-1)

    return (gamma / (gamma - 1.0)) * expected_tempered / integral_p_gamma.pow((gamma - 1.0) / gamma)


class TestGammaRobustVariationalELBO(BaseTestCase, unittest.TestCase):
    seed = 0

    def _make_model(self, batch_shape: torch.Size, num_inducing: int = 6) -> _TestApproximateGP:
        inducing_points = torch.randn(*batch_shape, num_inducing, 2, dtype=torch.float64)
        model = _TestApproximateGP(inducing_points).double()
        with torch.no_grad():
            variational_dist = model.variational_strategy._variational_distribution
            variational_dist.variational_mean.copy_(torch.randn_like(variational_dist.variational_mean) * 0.5)
            variational_dist.chol_variational_covar.mul_(0.7)
            model.variational_strategy.variational_params_initialized.fill_(1)
        return model

    def test_log_likelihood_term_matches_quadrature(self):
        mean = torch.tensor([-1.2, 0.0, 0.4, 1.7], dtype=torch.float64)
        variance = torch.tensor([0.15, 0.6, 1.1, 0.35], dtype=torch.float64)
        target = torch.tensor([-0.8, 0.5, -0.3, 2.1], dtype=torch.float64)
        variational_dist_f = MultivariateNormal(mean, DiagLinearOperator(variance))
        model = self._make_model(torch.Size())

        for gamma in (1.03, 1.5, 2.0):
            for noise_val in (0.5, 2.0):
                with self.subTest(gamma=gamma, noise=noise_val):
                    likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-6)).double()
                    likelihood.noise = noise_val
                    mll = GammaRobustVariationalELBO(likelihood, model, gamma=gamma, num_data=mean.numel())

                    actual = mll._log_likelihood_term(variational_dist_f, target)
                    expected = _quadrature_gamma_score(
                        mean,
                        variance,
                        target,
                        torch.tensor(noise_val, dtype=torch.float64),
                        gamma,
                    ).sum(-1)
                    self.assertAllClose(actual, expected, rtol=1e-6, atol=1e-6)

    def test_forward_combine_terms_and_batched(self):
        num_data = 20
        beta = 0.7
        for batch_shape in (torch.Size(), torch.Size([2, 3])):
            model = self._make_model(batch_shape)
            train_x = torch.randn(*batch_shape, 5, 2, dtype=torch.float64)
            train_y = torch.randn(*batch_shape, 5, dtype=torch.float64)
            output = model(train_x)
            expected_kl = model.variational_strategy.kl_divergence() * (beta / num_data)
            self.assertTrue(torch.all(expected_kl > 1e-2))

            for gamma in (1.03, 1.5, 2.0):
                for noise_val in (0.5, 2.0):
                    with self.subTest(batch_shape=batch_shape, gamma=gamma, noise=noise_val):
                        likelihood = GaussianLikelihood(
                            noise_constraint=GreaterThan(1e-6),
                            batch_shape=batch_shape,
                        ).double()
                        if batch_shape:
                            noise_tensor = torch.linspace(
                                noise_val * 0.75,
                                noise_val * 1.25,
                                math.prod(batch_shape),
                                dtype=torch.float64,
                            ).view(*batch_shape, 1)
                            likelihood.noise = noise_tensor
                        else:
                            noise_tensor = torch.tensor(noise_val, dtype=torch.float64)
                            likelihood.noise = noise_val

                        expected_ll = (
                            _quadrature_gamma_score(output.mean, output.variance, train_y, noise_tensor, gamma).sum(-1)
                            / output.event_shape[0]
                        )

                        mll_combined = GammaRobustVariationalELBO(
                            likelihood,
                            model,
                            gamma=gamma,
                            num_data=num_data,
                            beta=beta,
                            combine_terms=True,
                        )
                        combined = mll_combined(output, train_y)
                        self.assertEqual(combined.shape, batch_shape)
                        self.assertAllClose(combined, expected_ll - expected_kl, rtol=1e-6, atol=1e-6)

                        mll_split = GammaRobustVariationalELBO(
                            likelihood,
                            model,
                            gamma=gamma,
                            num_data=num_data,
                            beta=beta,
                            combine_terms=False,
                        )
                        ll, kl, log_prior = mll_split(output, train_y)
                        self.assertEqual(ll.shape, batch_shape)
                        self.assertAllClose(ll, expected_ll, rtol=1e-6, atol=1e-6)
                        self.assertAllClose(kl, expected_kl, rtol=1e-6, atol=1e-6)
                        self.assertAllClose(log_prior, torch.zeros_like(ll), rtol=1e-6, atol=1e-6)
                        self.assertAllClose(combined, ll - kl + log_prior, rtol=1e-6, atol=1e-6)

    def test_strict_propriety_recovers_true_noise(self):
        true_noise = 1.0
        nodes_np, weights_np = np.polynomial.hermite.hermgauss(64)
        nodes = torch.tensor(nodes_np, dtype=torch.float64)
        weights = torch.tensor(weights_np, dtype=torch.float64) / math.sqrt(math.pi)

        target = (math.sqrt(2.0 * true_noise) * nodes).unsqueeze(-1)
        variational_dist_f = MultivariateNormal(
            torch.zeros_like(target),
            DiagLinearOperator(torch.full_like(target, 1e-8)),
        )
        model = self._make_model(torch.Size())

        for gamma in (1.5, 2.0):
            expected_scores = {}
            for scale in (0.05, 0.25, 1.0, 2.0, 4.0):
                likelihood = GaussianLikelihood(noise_constraint=GreaterThan(1e-6)).double()
                likelihood.noise = scale * true_noise
                mll = GammaRobustVariationalELBO(likelihood, model, gamma=gamma, num_data=1)
                scores = mll._log_likelihood_term(variational_dist_f, target)
                expected_scores[scale] = (weights * scores).sum().item()

            for scale in (0.05, 0.25, 2.0, 4.0):
                with self.subTest(gamma=gamma, noise_scale=scale):
                    self.assertGreater(expected_scores[1.0], expected_scores[scale])


if __name__ == "__main__":
    unittest.main()
