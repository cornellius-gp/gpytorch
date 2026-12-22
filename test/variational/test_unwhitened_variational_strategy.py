#!/usr/bin/env python3

import unittest

import torch

import gpytorch
from gpytorch.test.variational_test_case import VariationalTestCase


class TestUnwhitenedVariationalGP(VariationalTestCase, unittest.TestCase):
    @property
    def batch_shape(self):
        return torch.Size([])

    @property
    def distribution_cls(self):
        return gpytorch.variational.CholeskyVariationalDistribution

    @property
    def mll_cls(self):
        return gpytorch.mlls.VariationalELBO

    @property
    def strategy_cls(self):
        return gpytorch.variational.UnwhitenedVariationalStrategy

    def test_training_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = super().test_training_iteration(*args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertFalse(ciq_mock.called)
        if self.distribution_cls == gpytorch.variational.CholeskyVariationalDistribution:
            self.assertEqual(cholesky_mock.call_count, 3)  # One for each forward pass, once for initialization
        else:
            self.assertEqual(cholesky_mock.call_count, 2)  # One for each forward pass

    def test_eval_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = super().test_eval_iteration(*args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertFalse(ciq_mock.called)
        self.assertEqual(cholesky_mock.call_count, 1)  # One to compute cache, that's it!

    def test_fantasy_call(self, *args, **kwargs):
        # we only want to check CholeskyVariationalDistribution
        if self.distribution_cls is gpytorch.variational.CholeskyVariationalDistribution:
            return super().test_fantasy_call(*args, **kwargs)

        with self.assertRaises(NotImplementedError):
            super().test_fantasy_call(*args, **kwargs)


class TestUnwhitenedPredictiveGP(TestUnwhitenedVariationalGP):
    @property
    def mll_cls(self):
        return gpytorch.mlls.PredictiveLogLikelihood


class TestUnwhitenedRobustVGP(TestUnwhitenedVariationalGP):
    @property
    def mll_cls(self):
        return gpytorch.mlls.GammaRobustVariationalELBO


class TestUnwhitenedMeanFieldVariationalGP(TestUnwhitenedVariationalGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.MeanFieldVariationalDistribution


class TestUnwhitenedMeanFieldPredictiveGP(TestUnwhitenedPredictiveGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.MeanFieldVariationalDistribution


class TestUnwhitenedMeanFieldRobustVGP(TestUnwhitenedRobustVGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.MeanFieldVariationalDistribution


class TestUnwhitenedDeltaVariationalGP(TestUnwhitenedVariationalGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.DeltaVariationalDistribution


class TestUnwhitenedDeltaPredictiveGP(TestUnwhitenedPredictiveGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.DeltaVariationalDistribution


class TestUnwhitenedDeltaRobustVGP(TestUnwhitenedRobustVGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.DeltaVariationalDistribution


class TestUnwhitenedDeltaAtInducingPoints(unittest.TestCase):
    def _make_model(self, inducing_points, batch_shape=torch.Size([]), num_tasks=None):
        class _Model(gpytorch.models.ApproximateGP):
            def __init__(self):
                strategy = gpytorch.variational.UnwhitenedVariationalStrategy(
                    self,
                    inducing_points,
                    gpytorch.variational.DeltaVariationalDistribution(inducing_points.size(-2), batch_shape),
                    learn_inducing_locations=False,
                )
                if num_tasks is not None:
                    strategy = gpytorch.variational.LMCVariationalStrategy(
                        strategy, num_tasks=num_tasks, num_latents=batch_shape[-1]
                    )
                super().__init__(strategy)
                self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch_shape)
                self.covar_module = gpytorch.kernels.RBFKernel(batch_shape=batch_shape)

            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

        return _Model()

    def _check_elbo_backward(self, model, likelihood, train_x, train_y, variational_distribution):
        mll = gpytorch.mlls.VariationalELBO(likelihood, model, num_data=train_x.size(-2))
        mll(model(train_x), train_y).sum().backward()
        grad = variational_distribution.variational_mean.grad
        self.assertTrue(grad.isfinite().all())
        self.assertGreater(grad.norm().item(), 0)

    def test_inducing_points_equal_inputs(self):
        x = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
        for batch_shape in (torch.Size([]), torch.Size([2])):
            for training in (True, False):
                with self.subTest(batch_shape=batch_shape, training=training):
                    model = self._make_model(x, batch_shape).double().train(training)
                    variational_distribution = model.variational_strategy._variational_distribution
                    output = model(x)
                    self.assertTrue(torch.equal(output.mean, variational_distribution.variational_mean))
                    self.assertTrue(torch.equal(output.covariance_matrix, torch.zeros(*batch_shape, 5, 5).to(x)))

                    # Should agree with the general case, up to jitter
                    nearby_output = model(x + 1e-6)
                    self.assertLess((output.mean - nearby_output.mean).abs().max().item(), 1e-2)
                    self.assertLess(nearby_output.variance.max().item(), 1e-4)

            likelihood = gpytorch.likelihoods.GaussianLikelihood()
            self._check_elbo_backward(model.train(), likelihood, x, x.squeeze(-1), variational_distribution)

    def test_inducing_points_equal_inputs_lmc(self):
        x = torch.linspace(0, 1, 5, dtype=torch.double).unsqueeze(-1)
        model = self._make_model(x, batch_shape=torch.Size([2]), num_tasks=3).double()
        variational_distribution = model.variational_strategy.base_variational_strategy._variational_distribution
        likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(num_tasks=3)
        self._check_elbo_backward(model, likelihood, x, x.expand(5, 3), variational_distribution)

        output = model.eval()(x)
        expected_mean = variational_distribution.variational_mean.mT @ model.variational_strategy.lmc_coefficients
        self.assertLess((output.mean - expected_mean).abs().max().item(), 1e-8)
        # The only variance is the jitter that is added by LMCVariationalStrategy
        expected_covar = torch.eye(15).to(x) * model.variational_strategy.jitter_val
        self.assertLess((output.covariance_matrix - expected_covar).abs().max().item(), 1e-8)


if __name__ == "__main__":
    unittest.main()
