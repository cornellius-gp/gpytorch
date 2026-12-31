#!/usr/bin/env python3

import unittest
from unittest.mock import MagicMock, patch

import torch

import gpytorch
from gpytorch.kernels import LinearKernel
from gpytorch.priors import NormalPrior
from gpytorch.test.base_kernel_test_case import BaseKernelTestCase


class TestLinearKernel(unittest.TestCase, BaseKernelTestCase):
    kernel_kwargs = {}

    def create_kernel_no_ard(self, **kwargs):
        return LinearKernel(**kwargs, **self.kernel_kwargs)

    def test_computes_linear_function_rectangular(self):
        a = torch.tensor([4, 2, 8], dtype=torch.float).view(3, 1)
        b = torch.tensor([0, 2, 1], dtype=torch.float).view(3, 1)

        kernel = self.create_kernel_no_ard().initialize(variance=1.0)
        kernel.eval()
        actual = torch.matmul(a, b.t())
        res = kernel(a, b).to_dense()
        self.assertLess(torch.norm(res - actual), 1e-4)

        # diag
        res = kernel(a, b).diagonal(dim1=-1, dim2=-2)
        actual = actual.diagonal(dim1=-1, dim2=-2)
        self.assertLess(torch.norm(res - actual), 1e-4)

    def test_equal_inputs_have_independent_gradients(self) -> None:
        kernel = self.create_kernel_no_ard().initialize(variance=1.0)
        x1 = torch.tensor([[1.0], [2.0]], requires_grad=True)
        x2 = x1.detach().clone().requires_grad_()

        for diag in (False, True):
            with self.subTest(diag=diag):
                actual = kernel(x1, x2, diag=diag).to_dense()
                expected = x1 @ x2.mT
                if diag:
                    expected = expected.diagonal()
                actual_grads = torch.autograd.grad(actual.sum(), (x1, x2))
                expected_grads = torch.autograd.grad(expected.sum(), (x1, x2))
                torch.testing.assert_close(actual_grads, expected_grads)

    def test_equal_inputs_have_independent_tangents(self) -> None:
        kernel = self.create_kernel_no_ard().initialize(variance=1.0)
        x = torch.tensor([[1.0], [2.0]])
        direction = torch.tensor([[3.0], [4.0]])

        with torch.no_grad():
            _, tangent = torch.func.jvp(
                lambda left, right: kernel(left, right).to_dense(),
                (x, x.clone()),
                (torch.zeros_like(x), direction),
            )
        torch.testing.assert_close(tangent, x @ direction.mT)

    def test_vmap_rectangular(self) -> None:
        kernel = self.create_kernel_no_ard().initialize(variance=1.0)
        x1 = torch.randn(3, 4, 2)
        x2 = torch.randn(3, 5, 2)
        actual = torch.vmap(lambda a, b: kernel(a, b).to_dense())(x1, x2)
        torch.testing.assert_close(actual, x1 @ x2.mT)

    def test_computes_linear_function_square(self):
        a = torch.tensor([[4, 1], [2, 0], [8, 3]], dtype=torch.float)

        kernel = self.create_kernel_no_ard().initialize(variance=3.14)
        kernel.eval()
        actual = torch.matmul(a, a.t()) * 3.14
        res = kernel(a, a).to_dense()
        self.assertLess(torch.norm(res - actual), 1e-4)

        # diag
        res = kernel(a, a).diagonal(dim1=-1, dim2=-2)
        actual = actual.diagonal(dim1=-1, dim2=-2)
        self.assertLess(torch.norm(res - actual), 1e-4)

        # batch_dims
        dim_group_a = a
        dim_group_a = dim_group_a.permute(1, 0).reshape(-1, 3)
        actual = 3.14 * torch.mul(dim_group_a.unsqueeze(-1), dim_group_a.unsqueeze(-2))
        res = kernel(a, a, last_dim_is_batch=True).to_dense()
        self.assertLess(torch.norm(res - actual), 1e-4)

        # batch_dims + diag
        res = kernel(a, a, last_dim_is_batch=True).diagonal(dim1=-1, dim2=-2)
        actual = torch.cat([actual[i].diagonal(dim1=-1, dim2=-2).unsqueeze(0) for i in range(actual.size(0))])
        self.assertLess(torch.norm(res - actual), 1e-4)

    def test_computes_linear_function_square_batch(self):
        a = torch.tensor([[[4, 1], [2, 0], [8, 3]], [[1, 1], [2, 1], [1, 3]]], dtype=torch.float)

        kernel = self.create_kernel_no_ard().initialize(variance=1.0)
        kernel.eval()
        actual = torch.matmul(a, a.transpose(-1, -2))
        res = kernel(a, a).to_dense()
        self.assertLess(torch.norm(res - actual), 1e-4)

        # diag
        res = kernel(a, a).diagonal(dim1=-1, dim2=-2)
        actual = torch.cat([actual[i].diagonal(dim1=-1, dim2=-2).unsqueeze(0) for i in range(actual.size(0))])
        self.assertLess(torch.norm(res - actual), 1e-4)

        # batch_dims
        dim_group_a = a
        dim_group_a = dim_group_a.transpose(-1, -2).unsqueeze(-1)
        actual = dim_group_a.matmul(dim_group_a.transpose(-2, -1))
        res = kernel(a, a, last_dim_is_batch=True).to_dense()
        self.assertLess(torch.norm(res - actual), 1e-4)

        # batch_dims + diag
        res = kernel(a, a, last_dim_is_batch=True).diagonal(dim1=-1, dim2=-2)
        actual = actual.diagonal(dim1=-2, dim2=-1)
        self.assertLess(torch.norm(res - actual), 1e-4)

    def _make_model(self, train_x, train_y, *, clone_input: bool = False):
        class _Model(gpytorch.models.ExactGP):
            def __init__(self, train_x, train_y):
                likelihood = gpytorch.likelihoods.GaussianLikelihood()
                super().__init__(train_x, train_y, likelihood)
                self.mean_module = gpytorch.means.ZeroMean()
                self.covar_module = LinearKernel()

            def forward(self, x):
                covar = self.covar_module(x, x.clone()) if clone_input else self.covar_module(x)
                return gpytorch.distributions.MultivariateNormal(self.mean_module(x), covar)

        return _Model(train_x, train_y)

    def test_active_dims_preserve_shared_input_root(self) -> None:
        x = torch.randn(5, 2, requires_grad=True)
        kernel = LinearKernel(active_dims=[0])
        actual = kernel(x, x).evaluate_kernel()
        self.assertIsInstance(actual, type(kernel(x).evaluate_kernel()))

    def test_prediction_with_cloned_input(self) -> None:
        x = torch.linspace(-1, 1, 10, dtype=torch.double).view(5, 2).requires_grad_()
        y = torch.linspace(0, 1, 5, dtype=torch.double)
        test_x = x.detach()[:2]
        reference = self._make_model(x, y).double().eval()
        model = self._make_model(x, y, clone_input=True).double().eval()
        expected = reference(test_x)
        actual = model(test_x)
        torch.testing.assert_close(actual.mean, expected.mean)
        torch.testing.assert_close(actual.covariance_matrix, expected.covariance_matrix)

    def test_prediction_strategy_low_rank(self):
        train_x = torch.rand(20, 3)  # d=3 < n=20
        train_y = torch.randn(20)
        model = self._make_model(train_x, train_y)
        test_x = torch.rand(5, 3)
        _wrapped = MagicMock(wraps=gpytorch.models.exact_prediction_strategies.LinearPredictionStrategy)
        with patch("gpytorch.models.exact_prediction_strategies.LinearPredictionStrategy", new=_wrapped) as ps_mock:
            model.eval()
            output = model.likelihood(model(test_x))
            _ = output.mean + output.variance
            self.assertTrue(ps_mock.called)

    def test_prediction_strategy_full_rank(self):
        train_x = torch.rand(3, 20)  # d=20 >= n=3
        train_y = torch.randn(3)
        model = self._make_model(train_x, train_y)
        test_x = torch.rand(2, 20)
        _wrapped = MagicMock(wraps=gpytorch.models.exact_prediction_strategies.DefaultPredictionStrategy)
        with patch("gpytorch.models.exact_prediction_strategies.DefaultPredictionStrategy", new=_wrapped) as ps_mock:
            model.eval()
            output = model.likelihood(model(test_x))
            _ = output.mean + output.variance
            self.assertTrue(ps_mock.called)

    def create_kernel_with_prior(self, variance_prior):
        return self.create_kernel_no_ard(variance_prior=variance_prior)

    def test_prior_type(self):
        """
        Raising TypeError if prior type is other than gpytorch.priors.Prior
        """
        self.create_kernel_with_prior(None)
        self.create_kernel_with_prior(NormalPrior(0, 1))
        self.assertRaises(TypeError, self.create_kernel_with_prior, 1)


class TestLinearKernelARD(TestLinearKernel):
    def test_kernel_ard(self) -> None:
        self.kernel_kwargs = {"ard_num_dims": 2}
        kernel = self.create_kernel_no_ard()
        self.assertEqual(kernel.ard_num_dims, 2)
        self.assertEqual(kernel.variance.shape, torch.Size([1, 2]))

    def test_computes_linear_function_rectangular(self):
        self.kernel_kwargs = {"ard_num_dims": 1}
        super().test_computes_linear_function_rectangular()

    def test_computes_linear_function_square_batch(self):
        self.kernel_kwargs = {"ard_num_dims": 2}
        super().test_computes_linear_function_square_batch()


if __name__ == "__main__":
    unittest.main()
