#!/usr/bin/env python3

import unittest
from unittest.mock import patch

import torch

import gpytorch
from gpytorch.test.base_test_case import BaseTestCase
from gpytorch.test.variational_test_case import VariationalTestCase
from gpytorch.variational.variational_strategy import ComputePredictiveUpdates


class TestVariationalGP(VariationalTestCase, unittest.TestCase):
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
        return gpytorch.variational.VariationalStrategy

    def test_training_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = super().test_training_iteration(*args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertEqual(cholesky_mock.call_count, 2)  # One for each forward pass
        self.assertFalse(ciq_mock.called)

    def test_eval_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = super().test_eval_iteration(*args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertEqual(cholesky_mock.call_count, 1)  # One to compute cache, that's it!
        self.assertFalse(ciq_mock.called)

    def test_fantasy_call(self, *args, **kwargs):
        if self.distribution_cls is gpytorch.variational.DeltaVariationalDistribution:
            with self.assertRaises(NotImplementedError):
                super().test_fantasy_call(*args, **kwargs)
            return

        return super().test_fantasy_call(*args, **kwargs)

    def test_forward_train_eval(self, *args, **kwargs):
        num_inducing = 5

        model, _ = self._make_model_and_likelihood(
            num_inducing=num_inducing,
            batch_shape=self.batch_shape,
            strategy_cls=self.strategy_cls,
            distribution_cls=self.distribution_cls,
        )

        train_x = torch.randn(*self.batch_shape, num_inducing + 1, 2)

        # More data than the number of inducing points; this code path uses the custom autograd function
        model.train()
        with patch.object(ComputePredictiveUpdates, "forward", wraps=ComputePredictiveUpdates.forward) as mock_forward:
            predictive_dist1 = model(train_x)
            mock_forward.assert_called()

        # This should execute the other code path without calling the custom autograd function
        model.eval()
        with patch.object(ComputePredictiveUpdates, "forward", wraps=ComputePredictiveUpdates.forward) as mock_forward:
            predictive_dist2 = model(train_x)
            mock_forward.assert_not_called()

        # The train mode and eval mode should produce the same predictive mean and variance
        self.assertAllClose(predictive_dist1.mean, predictive_dist2.mean)
        self.assertAllClose(predictive_dist1.variance, predictive_dist2.variance)


class TestPredictiveGP(TestVariationalGP):
    @property
    def mll_cls(self):
        return gpytorch.mlls.PredictiveLogLikelihood


class TestRobustVGP(TestVariationalGP):
    @property
    def mll_cls(self):
        return gpytorch.mlls.GammaRobustVariationalELBO


class TestMeanFieldVariationalGP(TestVariationalGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.MeanFieldVariationalDistribution


class TestMeanFieldPredictiveGP(TestPredictiveGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.MeanFieldVariationalDistribution


class TestMeanFieldRobustVGP(TestRobustVGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.MeanFieldVariationalDistribution


class TestDeltaVariationalGP(TestVariationalGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.DeltaVariationalDistribution


class TestDeltaPredictiveGP(TestPredictiveGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.DeltaVariationalDistribution


class TestDeltaRobustVGP(TestRobustVGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.DeltaVariationalDistribution


class TestNGDVariationalGP(TestVariationalGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.NaturalVariationalDistribution

    def test_training_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = VariationalTestCase.test_training_iteration(self, *args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertEqual(cholesky_mock.call_count, 6)  # Three for each forward pass
        self.assertFalse(ciq_mock.called)

    def test_eval_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = VariationalTestCase.test_eval_iteration(self, *args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertEqual(cholesky_mock.call_count, 3)  # One to compute cache + 2 to compute variational distribution
        self.assertFalse(ciq_mock.called)


class TestTrilNGDVariationalGP(TestVariationalGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.TrilNaturalVariationalDistribution


class TestPseudoPoints(BaseTestCase, unittest.TestCase):
    seed = 0

    def _make_model(self, inducing_points, variational_distribution, batch_shape=None):
        batch_shape = torch.Size([]) if batch_shape is None else batch_shape

        class _SVGPModel(gpytorch.models.ApproximateGP):
            def __init__(self):
                strategy = gpytorch.variational.VariationalStrategy(
                    self, inducing_points, variational_distribution, learn_inducing_locations=True, jitter_val=1e-4
                )
                super().__init__(strategy)
                self.mean_module = gpytorch.means.ConstantMean(batch_shape=batch_shape)
                self.covar_module = gpytorch.kernels.ScaleKernel(
                    gpytorch.kernels.RBFKernel(batch_shape=batch_shape), batch_shape=batch_shape
                )
                self.likelihood = gpytorch.likelihoods.GaussianLikelihood(batch_shape=batch_shape)

            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

        return _SVGPModel()

    def test_pseudo_points_match_cholesky_equivalence(self):
        num_inducing = 6
        inducing_points = torch.linspace(-1, 1, num_inducing).unsqueeze(-1)
        test_x = torch.linspace(-1.2, 1.2, 10).unsqueeze(-1)

        # Build a reference Cholesky distribution with diagonal covariance so MeanField can match it too
        mean = torch.randn(num_inducing) * 0.5
        std = torch.rand(num_inducing) * 0.4 + 0.2
        covar_diag = std.pow(2)

        chol_dist = gpytorch.variational.CholeskyVariationalDistribution(num_inducing)
        mf_dist = gpytorch.variational.MeanFieldVariationalDistribution(num_inducing)
        nat_dist = gpytorch.variational.NaturalVariationalDistribution(num_inducing)
        tril_nat_dist = gpytorch.variational.TrilNaturalVariationalDistribution(num_inducing)

        with torch.no_grad():
            chol_dist.variational_mean.copy_(mean)
            chol_dist.chol_variational_covar.copy_(torch.diag(std))

            mf_dist.variational_mean.copy_(mean)
            mf_dist._variational_stddev.copy_(std)

            prec = torch.diag(1.0 / covar_diag)
            nat_dist.natural_vec.copy_(prec @ mean)
            nat_dist.natural_mat.copy_(-0.5 * prec)

            tril_nat_dist.natural_vec.copy_(prec @ mean)
            tril_nat_dist.natural_tril_mat.copy_(torch.diag(1.0 / std))

        ref_model = self._make_model(inducing_points, chol_dist)
        ref_model.variational_strategy.variational_params_initialized.fill_(1)
        ref_model.eval()
        ref_covar, ref_mean = ref_model.variational_strategy.pseudo_points
        with torch.no_grad():
            ref_exact_pred = ref_model.variational_strategy.amortized_exact_gp()(test_x)
            fant_x = torch.tensor([[0.1], [0.6]])
            fant_y = torch.tensor([0.3, -0.4])
            ref_fant_pred = ref_model.get_fantasy_model(fant_x, fant_y)(test_x)

        for dist in (mf_dist, nat_dist, tril_nat_dist):
            model = self._make_model(inducing_points, dist)
            model.variational_strategy.variational_params_initialized.fill_(1)
            model.eval()
            covar, pseudo_mean = model.variational_strategy.pseudo_points
            self.assertAllClose(covar, ref_covar, rtol=1e-4, atol=1e-5)
            self.assertAllClose(pseudo_mean, ref_mean, rtol=1e-4, atol=1e-5)

            # Verify exact GP inference with pseudo-observations (K_MM + D_a, pseudo_mean) matches variational posterior
            with torch.no_grad():
                var_pred = model(test_x)
                K_mm = model.covar_module(inducing_points).to_dense()
                K_xm = model.covar_module(test_x, inducing_points).to_dense()
                K_xx = model.covar_module(test_x).to_dense()
                obs_cov = K_mm + covar
                alpha = torch.linalg.solve(obs_cov, pseudo_mean).squeeze(-1)
                pseudo_post_mean = K_xm @ alpha
                pseudo_post_cov = K_xx - K_xm @ torch.linalg.solve(obs_cov, K_xm.mT)
                self.assertAllClose(pseudo_post_mean, var_pred.mean, rtol=1e-2, atol=1e-3)
                self.assertAllClose(pseudo_post_cov.diagonal(), var_pred.variance, rtol=1e-2, atol=1e-3)

                exact_pred = model.variational_strategy.amortized_exact_gp()(test_x)
                fant_pred = model.get_fantasy_model(fant_x, fant_y)(test_x)
            self.assertAllClose(exact_pred.mean, ref_exact_pred.mean, rtol=1e-4, atol=1e-5)
            self.assertAllClose(exact_pred.variance, ref_exact_pred.variance, rtol=1e-4, atol=1e-5)
            self.assertAllClose(fant_pred.mean, ref_fant_pred.mean, rtol=1e-4, atol=1e-5)
            self.assertAllClose(fant_pred.variance, ref_fant_pred.variance, rtol=1e-4, atol=1e-5)

        # Also compare full (non-diagonal) covariance across Cholesky, Natural, and TrilNatural
        raw = torch.randn(num_inducing, num_inducing) * 0.25
        full_covar = raw @ raw.mT + 0.1 * torch.eye(num_inducing)
        chol_factor = torch.linalg.cholesky(full_covar)
        prec_full = torch.linalg.inv(full_covar)
        tril_prec = torch.linalg.solve_triangular(chol_factor, torch.eye(num_inducing), upper=False)

        chol_full = gpytorch.variational.CholeskyVariationalDistribution(num_inducing)
        nat_full = gpytorch.variational.NaturalVariationalDistribution(num_inducing)
        tril_full = gpytorch.variational.TrilNaturalVariationalDistribution(num_inducing)
        with torch.no_grad():
            chol_full.variational_mean.copy_(mean)
            chol_full.chol_variational_covar.copy_(chol_factor)
            nat_full.natural_vec.copy_(prec_full @ mean)
            nat_full.natural_mat.copy_(-0.5 * prec_full)
            tril_full.natural_vec.copy_(prec_full @ mean)
            tril_full.natural_tril_mat.copy_(tril_prec)

        ref_full_covar, ref_full_mean = self._make_model(inducing_points, chol_full).variational_strategy.pseudo_points
        for dist in (nat_full, tril_full):
            covar, pseudo_mean = self._make_model(inducing_points, dist).variational_strategy.pseudo_points
            self.assertAllClose(covar, ref_full_covar, rtol=1e-3, atol=1e-4)
            self.assertAllClose(pseudo_mean, ref_full_mean, rtol=1e-3, atol=1e-4)

    def test_single_inducing_point_and_singleton_batch_dims(self):
        for dist_cls in (
            gpytorch.variational.CholeskyVariationalDistribution,
            gpytorch.variational.MeanFieldVariationalDistribution,
            gpytorch.variational.NaturalVariationalDistribution,
            gpytorch.variational.TrilNaturalVariationalDistribution,
        ):
            for batch_shape in (torch.Size([]), torch.Size([1]), torch.Size([3, 1])):
                inducing_points = torch.tensor([[0.25, -0.5]]).expand(*batch_shape, 1, 2).clone()
                dist = dist_cls(1, batch_shape=batch_shape)
                model = self._make_model(inducing_points, dist, batch_shape=batch_shape)

                pseudo_covar, pseudo_mean = model.variational_strategy.pseudo_points
                self.assertEqual(pseudo_covar.shape, torch.Size([*batch_shape, 1, 1]))
                self.assertEqual(pseudo_mean.shape, torch.Size([*batch_shape, 1, 1]))

                fant_x = torch.randn(*batch_shape, 3, 2)
                fant_y = torch.randn(*batch_shape, 3)
                fant_model = model.get_fantasy_model(fant_x, fant_y)
                self.assertIsInstance(fant_model, gpytorch.models.ExactGP)
                fant_model.eval()
                with torch.no_grad():
                    pred = fant_model(torch.randn(*batch_shape, 2, 2))
                self.assertEqual(pred.mean.shape, torch.Size([*batch_shape, 2]))

    def test_delta_variational_distribution_rejected(self):
        inducing_points = torch.linspace(0, 1, 5).unsqueeze(-1)
        delta_dist = gpytorch.variational.DeltaVariationalDistribution(5)
        self.assertFalse(delta_dist.has_pseudo_point_support)
        with self.assertRaises(NotImplementedError):
            delta_dist.pseudo_point_moments()

        model = self._make_model(inducing_points, delta_dist)
        with self.assertRaises(NotImplementedError):
            _ = model.variational_strategy.pseudo_points
        with self.assertRaises(NotImplementedError):
            model.get_fantasy_model(torch.randn(3, 1), torch.randn(3))

    def test_numerical_stability_near_singular_and_non_psd(self):
        num_inducing = 5
        inducing_points = torch.linspace(-1, 1, num_inducing).unsqueeze(-1)

        # Near-singular (zero stddev) MeanField distribution
        mf_zero = gpytorch.variational.MeanFieldVariationalDistribution(num_inducing)
        with torch.no_grad():
            mf_zero._variational_stddev.zero_()
        model_zero = self._make_model(inducing_points, mf_zero)
        covar_zero, mean_zero = model_zero.variational_strategy.pseudo_points
        self.assertTrue(torch.isfinite(covar_zero).all())
        self.assertTrue(torch.isfinite(mean_zero).all())
        self.assertGreater(torch.linalg.eigvalsh(covar_zero).min().item(), 0.0)

        # Non-PSD intermediate inducing_covar (S > I) triggers NotPSDError fallback cleanly
        for dist in (
            gpytorch.variational.CholeskyVariationalDistribution(num_inducing),
            gpytorch.variational.MeanFieldVariationalDistribution(num_inducing),
        ):
            with torch.no_grad():
                if isinstance(dist, gpytorch.variational.CholeskyVariationalDistribution):
                    dist.chol_variational_covar.mul_(2.0)
                else:
                    dist._variational_stddev.mul_(2.0)
            model_non_psd = self._make_model(inducing_points, dist)
            covar_psd, mean_psd = model_non_psd.variational_strategy.pseudo_points
            self.assertTrue(torch.isfinite(covar_psd).all())
            self.assertTrue(torch.isfinite(mean_psd).all())
            self.assertGreater(torch.linalg.eigvalsh(covar_psd).min().item(), 0.0)
            fant_model = model_non_psd.get_fantasy_model(torch.randn(3, 1), torch.randn(3))
            self.assertIsInstance(fant_model, gpytorch.models.ExactGP)


class TestComputePredictiveUpdates(BaseTestCase, unittest.TestCase):
    def create_inputs(self):
        m = 2
        n = 3

        chol = torch.rand(m, m).tril_().requires_grad_(True)
        induc_data_covar = torch.rand(m, n).requires_grad_(True)

        middle = torch.rand(m, m)
        middle = middle + middle.mT
        middle.requires_grad_(True)

        inducing_values = torch.randn(m).requires_grad_(True)

        return chol, induc_data_covar, middle, inducing_values

    def test_forward_backward(self):
        chol, induc_data_covar, middle, inducing_values = self.create_inputs()

        # Custom autograd function
        mean_update, variance_update = ComputePredictiveUpdates.apply(chol, induc_data_covar, middle, inducing_values)

        loss = mean_update.sum() + variance_update.sum()
        loss.backward()

        # Compute the ground truth
        chol_ref = chol.detach().clone().requires_grad_(True)
        induc_data_covar_ref = induc_data_covar.detach().clone().requires_grad_(True)
        middle_ref = middle.detach().clone().requires_grad_(True)
        inducing_values_ref = inducing_values.detach().clone().requires_grad_(True)

        interp_term_ref = torch.linalg.solve_triangular(chol_ref, induc_data_covar_ref, upper=False)
        mean_update_ref = (interp_term_ref.mT @ inducing_values_ref.unsqueeze(-1)).squeeze(-1)
        variance_update_ref = torch.sum(
            interp_term_ref.mT * (interp_term_ref.mT @ middle_ref),
            dim=-1,
        )

        loss_ref = mean_update_ref.sum() + variance_update_ref.sum()
        loss_ref.backward()

        # Assert that the forward outputs are the same
        self.assertAllClose(mean_update, mean_update_ref)
        self.assertAllClose(variance_update, variance_update_ref)

        # Now assert that the derivatives are the same
        self.assertAllClose(chol.grad, chol_ref.grad)
        self.assertAllClose(induc_data_covar.grad, induc_data_covar_ref.grad)
        self.assertAllClose(middle.grad, middle_ref.grad)
        self.assertAllClose(inducing_values.grad, inducing_values_ref.grad)


if __name__ == "__main__":
    unittest.main()
