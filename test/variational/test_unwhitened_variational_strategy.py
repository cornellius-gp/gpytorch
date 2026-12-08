#!/usr/bin/env python3

import unittest

import torch

import gpytorch
from gpytorch.test.base_test_case import BaseTestCase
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
        if self.distribution_cls is gpytorch.variational.DeltaVariationalDistribution:
            with self.assertRaises(NotImplementedError):
                super().test_fantasy_call(*args, **kwargs)
            return

        return super().test_fantasy_call(*args, **kwargs)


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


class TestUnwhitenedNGDVariationalGP(TestUnwhitenedVariationalGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.NaturalVariationalDistribution

    def test_training_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = VariationalTestCase.test_training_iteration(self, *args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertFalse(ciq_mock.called)
        self.assertEqual(cholesky_mock.call_count, 6)  # 2 strategy forwards + 4 dist forwards

    def test_eval_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = VariationalTestCase.test_eval_iteration(self, *args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertFalse(ciq_mock.called)
        self.assertEqual(cholesky_mock.call_count, 3)  # 1 strategy cache + 2 dist forwards


class TestUnwhitenedTrilNGDVariationalGP(TestUnwhitenedVariationalGP):
    @property
    def distribution_cls(self):
        return gpytorch.variational.TrilNaturalVariationalDistribution

    def test_training_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = VariationalTestCase.test_training_iteration(self, *args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertFalse(ciq_mock.called)
        self.assertEqual(cholesky_mock.call_count, 4)  # 2 init (cholesky + solve) + 2 strategy forwards

    def test_eval_iteration(self, *args, **kwargs):
        cg_mock, cholesky_mock, ciq_mock = VariationalTestCase.test_eval_iteration(self, *args, **kwargs)
        self.assertFalse(cg_mock.called)
        self.assertFalse(ciq_mock.called)
        self.assertEqual(cholesky_mock.call_count, 1)  # 1 strategy cache


class TestUnwhitenedPseudoPoints(BaseTestCase, unittest.TestCase):
    seed = 0

    def _make_model(self, inducing_points, variational_distribution, batch_shape=None, jitter_val=1e-4):
        batch_shape = torch.Size([]) if batch_shape is None else batch_shape

        class _UnwhitenedSVGPModel(gpytorch.models.ApproximateGP):
            def __init__(self):
                strategy = gpytorch.variational.UnwhitenedVariationalStrategy(
                    self,
                    inducing_points,
                    variational_distribution,
                    learn_inducing_locations=True,
                    jitter_val=jitter_val,
                )
                super().__init__(strategy)
                self.mean_module = gpytorch.means.ZeroMean(batch_shape=batch_shape)
                self.covar_module = gpytorch.kernels.ScaleKernel(
                    gpytorch.kernels.RBFKernel(batch_shape=batch_shape), batch_shape=batch_shape
                )
                self.likelihood = gpytorch.likelihoods.GaussianLikelihood(batch_shape=batch_shape)

            def forward(self, x):
                return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))

        return _UnwhitenedSVGPModel()

    def test_pseudo_points_match_cholesky_equivalence(self):
        num_inducing = 4
        inducing_points = torch.linspace(-2, 2, num_inducing).unsqueeze(-1)
        test_x = torch.linspace(-2.2, 2.2, 8).unsqueeze(-1)

        mean = torch.randn(num_inducing) * 0.5
        # Ensure S < Kmm and S >> jitter_val so D_a is well-conditioned for the exact posterior check
        std = torch.full((num_inducing,), 0.1)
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

        ref_model = self._make_model(inducing_points, chol_dist, jitter_val=1e-6)
        ref_model.variational_strategy.variational_params_initialized.fill_(1)
        ref_model.eval()
        ref_covar, ref_mean = ref_model.variational_strategy.pseudo_points
        with torch.no_grad():
            ref_exact_pred = ref_model.variational_strategy.amortized_exact_gp()(test_x)
            fant_x = torch.tensor([[0.1], [0.6]])
            fant_y = torch.tensor([0.3, -0.4])
            ref_fant_pred = ref_model.get_fantasy_model(fant_x, fant_y)(test_x)

        for dist in (mf_dist, nat_dist, tril_nat_dist):
            model = self._make_model(inducing_points, dist, jitter_val=1e-6)
            model.variational_strategy.variational_params_initialized.fill_(1)
            model.eval()
            covar, pseudo_mean = model.variational_strategy.pseudo_points
            self.assertAllClose(covar, ref_covar, rtol=1e-4, atol=1e-5)
            self.assertAllClose(pseudo_mean, ref_mean, rtol=1e-4, atol=1e-5)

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
        raw = torch.randn(num_inducing, num_inducing) * 0.1
        full_covar = raw @ raw.mT + 0.05 * torch.eye(num_inducing)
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
        model = self._make_model(inducing_points, delta_dist)
        with self.assertRaises(NotImplementedError):
            _ = model.variational_strategy.pseudo_points
        with self.assertRaises(NotImplementedError):
            model.get_fantasy_model(torch.randn(3, 1), torch.randn(3))

    def test_numerical_stability_near_singular_and_non_psd(self):
        num_inducing = 5
        inducing_points = torch.linspace(-1, 1, num_inducing).unsqueeze(-1)

        mf_zero = gpytorch.variational.MeanFieldVariationalDistribution(num_inducing)
        with torch.no_grad():
            mf_zero._variational_stddev.zero_()
        model_zero = self._make_model(inducing_points, mf_zero)
        covar_zero, mean_zero = model_zero.variational_strategy.pseudo_points
        self.assertTrue(torch.isfinite(covar_zero).all())
        self.assertTrue(torch.isfinite(mean_zero).all())
        self.assertGreater(torch.linalg.eigvalsh(covar_zero).min().item(), 0.0)

        for dist in (
            gpytorch.variational.CholeskyVariationalDistribution(num_inducing),
            gpytorch.variational.MeanFieldVariationalDistribution(num_inducing),
        ):
            with torch.no_grad():
                if isinstance(dist, gpytorch.variational.CholeskyVariationalDistribution):
                    dist.chol_variational_covar.mul_(3.0)
                else:
                    dist._variational_stddev.mul_(3.0)
            model_non_psd = self._make_model(inducing_points, dist)
            covar_psd, mean_psd = model_non_psd.variational_strategy.pseudo_points
            self.assertTrue(torch.isfinite(covar_psd).all())
            self.assertTrue(torch.isfinite(mean_psd).all())
            self.assertGreater(torch.linalg.eigvalsh(covar_psd).min().item(), 0.0)
            fant_model = model_non_psd.get_fantasy_model(torch.randn(3, 1), torch.randn(3))
            self.assertIsInstance(fant_model, gpytorch.models.ExactGP)


if __name__ == "__main__":
    unittest.main()
