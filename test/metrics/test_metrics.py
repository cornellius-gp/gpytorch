import math
import unittest

import torch

import gpytorch
from gpytorch.distributions import MultitaskMultivariateNormal, MultivariateNormal
from gpytorch.kernels import MultitaskKernel, RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood, MultitaskGaussianLikelihood
from gpytorch.means import ConstantMean, MultitaskMean
from gpytorch.metrics import (  # average_coverage_error,
    mean_absolute_error,
    mean_squared_error,
    mean_standardized_log_loss,
    negative_log_predictive_density,
    quantile_coverage_error,
    standardized_mean_squared_error,
)
from gpytorch.models import ExactGP
from gpytorch.test.base_test_case import BaseTestCase


class ExactGPModel(ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)


class ExactMultiTaskGPModel(ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = MultitaskMean(ConstantMean(), num_tasks=2)
        self.covar_module = MultitaskKernel(RBFKernel(), num_tasks=2, rank=1)

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultitaskMultivariateNormal(mean_x, covar_x)


class TestMetricsSingleTask(unittest.TestCase):
    def setUp(self, batch_shape=None):
        train_x, train_y = self.create_data_and_labels(batch_shape=batch_shape)
        untrained_model = self.create_model(train_x, train_y)
        self.trained_model = self.train_model(untrained_model, train_x, train_y)
        self.untrained_model = self.create_model(train_x, train_y)
        self.testing_pts = self.create_data_and_labels(batch_shape=batch_shape, is_training=False)
        self.train_x = train_x
        self.train_y = train_y

    def create_model(self, train_x, train_y):
        likelihood = GaussianLikelihood(batch_shape=train_x.shape[:-2])
        model = ExactGPModel(train_x, train_y, likelihood)
        # assume determinisim
        return model

    def create_data_and_labels(self, n=20, batch_shape=None, seed=0, is_training=True):
        input_range = [0.0, 1.0] if is_training else [1.0, 1.2]
        torch.random.manual_seed(seed)
        if batch_shape is None:
            batch_shape = torch.Size()
        inputs = torch.linspace(*input_range, n).view(-1, 1).contiguous()
        if batch_shape != torch.Size():
            inputs = inputs.unsqueeze(0)
            inputs = inputs.repeat(*batch_shape, 1, 1)
        labels = torch.sin(inputs * (2 * math.pi)) + torch.randn_like(inputs) * 0.1
        return inputs, labels.squeeze()

    def get_metric(self, model, likelihood, train_data, labels, metric, **kwargs):
        model.eval()
        likelihood.eval()
        pred_dist = likelihood(model(train_data))
        return metric(pred_dist, labels, **kwargs)

    def train_model(self, model, train_x, train_y):
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        model.train()
        model.likelihood.train()
        for _ in range(10):
            optimizer.zero_grad()
            output = model(train_x)
            loss = -mll(output, train_y).sum()
            loss.backward()
            optimizer.step()

        return model

    def check_metric(self, metric, **kwargs):
        init_value = self.get_metric(
            self.untrained_model,
            self.untrained_model.likelihood,
            *self.testing_pts,
            metric,
            **kwargs,
        )
        final_value = self.get_metric(
            self.trained_model,
            self.trained_model.likelihood,
            *self.testing_pts,
            metric,
            **kwargs,
        )
        return init_value, final_value

    def _test_metric(self, metric, should_check_differentiable=True, **kwargs):
        init_value, final_value = self.check_metric(metric, **kwargs)
        self.assertEqual(final_value.shape, self.train_y.shape[:-1])
        self.assertTrue(torch.all(final_value <= init_value))
        if should_check_differentiable:
            self.assertTrue(final_value.requires_grad)  # check that the metric is differentiable

    def test_mean_absolute_error(self):
        self._test_metric(mean_absolute_error)

    def test_mean_squared_error(self):
        self._test_metric(mean_squared_error)

    def test_negative_log_predictive_density(self):
        self._test_metric(negative_log_predictive_density)

    def test_mean_standardized_log_loss(self):
        self._test_metric(mean_standardized_log_loss)

    def test_standardized_mean_squared_error(self):
        self._test_metric(standardized_mean_squared_error)

    def test_quantile_coverage_error(self):
        self._test_metric(
            quantile_coverage_error,
            should_check_differentiable=False,
            quantile=95.0,
        )
        # check that negative or very positive quantile coverages raise errors
        with self.assertRaises(NotImplementedError):
            self.get_metric(
                self.untrained_model,
                self.untrained_model.likelihood,
                *self.testing_pts,
                quantile_coverage_error,
                quantile=-1.0,
            )
        with self.assertRaises(NotImplementedError):
            self.get_metric(
                self.untrained_model,
                self.untrained_model.likelihood,
                *self.testing_pts,
                quantile_coverage_error,
                quantile=1000.0,
            )


class TestMetricsBatchedSingleTask(TestMetricsSingleTask):
    def setUp(self):
        batch_shape = torch.Size((4,))
        super().setUp(batch_shape=batch_shape)


class TestMetricsMultiTask(TestMetricsSingleTask):
    def create_data_and_labels(self, n=20, batch_shape=None, seed=0, is_training=True):
        input_range = [0.0, 1.0] if is_training else [1.0, 1.2]
        torch.random.manual_seed(seed)
        if batch_shape is None:
            batch_shape = torch.Size()
        inputs = torch.linspace(*input_range, n).view(-1, 1).contiguous()
        if batch_shape != torch.Size():
            inputs = inputs.unsqueeze(0)
            inputs = inputs.repeat(*batch_shape, 1, 1)
        labels = torch.cat(
            [
                torch.sin(inputs * (2 * math.pi)) + torch.randn_like(inputs) * 0.1,
                torch.cos(inputs * (2 * math.pi)) + torch.randn_like(inputs) * 0.1,
            ],
            -1,
        )
        return inputs, labels.squeeze().contiguous()

    def create_model(self, train_x, train_y):
        likelihood = MultitaskGaussianLikelihood(num_tasks=2)
        model = ExactMultiTaskGPModel(train_x, train_y, likelihood)
        return model

    def _test_metric(self, metric, should_check_differentiable=True, **kwargs):
        init_value, final_value = self.check_metric(metric, **kwargs)
        # here the trailing dimension is the number of tasks
        self.assertEqual(
            final_value.shape,
            torch.Size(
                (
                    *self.train_y.shape[:-2],
                    self.train_y.shape[-1],
                )
            ),
        )
        self.assertTrue(torch.all(final_value.mean() <= init_value.mean()))
        if should_check_differentiable:
            self.assertTrue(final_value.requires_grad)  # check that the metric is differentiable

    def test_negative_log_predictive_density(self):
        init_value, final_value = self.check_metric(negative_log_predictive_density)
        self.assertEqual(final_value.shape, self.train_y.shape[:-2])
        self.assertTrue(torch.all(final_value <= init_value))
        self.assertTrue(final_value.requires_grad)  # check that the metric is differentiable


class TestMetricsBatchedMultiTask(TestMetricsMultiTask):
    def setUp(self):
        batch_shape = torch.Size((4,))
        super().setUp(batch_shape=batch_shape)


class TestMetricsCorrectness(BaseTestCase, unittest.TestCase):
    @staticmethod
    def _make_single_task_dist(mean: torch.Tensor, variances: torch.Tensor) -> MultivariateNormal:
        covar = torch.diag_embed(variances)
        return MultivariateNormal(mean, covar)

    @staticmethod
    def _make_multitask_dist(mean: torch.Tensor, variances: torch.Tensor) -> MultitaskMultivariateNormal:
        flat_var = variances.reshape(*variances.shape[:-2], -1)
        covar = torch.diag_embed(flat_var)
        return MultitaskMultivariateNormal(mean, covar)

    def test_mean_absolute_error_values(self):
        mean = torch.tensor([1.0, 2.0, 3.0])
        test_y = torch.tensor([1.5, 0.0, 2.0])
        dist = self._make_single_task_dist(mean, torch.ones_like(mean))
        self.assertAllClose(mean_absolute_error(dist, test_y), torch.tensor(3.5 / 3.0))

        # Batched single-task
        batched_mean = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        batched_y = torch.tensor([[1.5, 0.0, 2.0], [1.0, -2.0, 3.0]])
        batched_dist = self._make_single_task_dist(batched_mean, torch.ones_like(batched_mean))
        self.assertAllClose(mean_absolute_error(batched_dist, batched_y), torch.tensor([3.5 / 3.0, 2.0]))

        # Multitask
        mt_mean = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
        mt_y = torch.tensor([[1.0, 1.0], [4.0, 1.0], [0.0, 5.0]])
        mt_dist = self._make_multitask_dist(mt_mean, torch.ones_like(mt_mean))
        self.assertAllClose(mean_absolute_error(mt_dist, mt_y), torch.tensor([5.0 / 3.0, 4.0 / 3.0]))

        # Batched multitask
        bmt_mean = torch.stack([mt_mean, torch.zeros_like(mt_mean)])
        bmt_y = torch.stack([mt_y, torch.full_like(mt_y, 2.0)])
        bmt_dist = self._make_multitask_dist(bmt_mean, torch.ones_like(bmt_mean))
        self.assertAllClose(
            mean_absolute_error(bmt_dist, bmt_y),
            torch.tensor([[5.0 / 3.0, 4.0 / 3.0], [2.0, 2.0]]),
        )

    def test_mean_squared_error_values(self):
        mean = torch.tensor([1.0, 2.0, 3.0])
        test_y = torch.tensor([2.0, 4.0, 0.0])
        dist = self._make_single_task_dist(mean, torch.ones_like(mean))
        expected_mse = torch.tensor(14.0 / 3.0)
        self.assertAllClose(mean_squared_error(dist, test_y, squared=True), expected_mse)
        self.assertAllClose(mean_squared_error(dist, test_y, squared=False), expected_mse.sqrt())

        # Batched single-task
        batched_mean = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        batched_y = torch.tensor([[2.0, 4.0, 0.0], [1.0, 1.0, 2.0]])
        batched_dist = self._make_single_task_dist(batched_mean, torch.ones_like(batched_mean))
        expected_batched_mse = torch.tensor([14.0 / 3.0, 2.0])
        self.assertAllClose(mean_squared_error(batched_dist, batched_y, squared=True), expected_batched_mse)
        self.assertAllClose(mean_squared_error(batched_dist, batched_y, squared=False), expected_batched_mse.sqrt())

        # Multitask
        mt_mean = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
        mt_y = torch.tensor([[1.0, 1.0], [4.0, 1.0], [0.0, 5.0]])
        mt_dist = self._make_multitask_dist(mt_mean, torch.ones_like(mt_mean))
        expected_mt_mse = torch.tensor([13.0 / 3.0, 10.0 / 3.0])
        self.assertAllClose(mean_squared_error(mt_dist, mt_y, squared=True), expected_mt_mse)
        self.assertAllClose(mean_squared_error(mt_dist, mt_y, squared=False), expected_mt_mse.sqrt())

    def test_standardized_mean_squared_error_values(self):
        mean = torch.tensor([1.0, 2.0, 3.0])
        test_y = torch.tensor([2.0, 4.0, 0.0])  # sample var = 4.0
        dist = self._make_single_task_dist(mean, torch.ones_like(mean))
        expected = torch.tensor((14.0 / 3.0) / 4.0)
        self.assertAllClose(standardized_mean_squared_error(dist, test_y), expected)

        # Batched single-task
        batched_mean = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        batched_y = torch.tensor([[2.0, 4.0, 0.0], [1.0, 1.0, 2.0]])
        batched_dist = self._make_single_task_dist(batched_mean, torch.ones_like(batched_mean))
        expected_batched = torch.tensor([14.0 / 3.0, 2.0]) / batched_y.var()
        self.assertAllClose(standardized_mean_squared_error(batched_dist, batched_y), expected_batched)

        # Multitask
        mt_mean = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
        mt_y = torch.tensor([[1.0, 1.0], [4.0, 1.0], [0.0, 5.0]])
        mt_dist = self._make_multitask_dist(mt_mean, torch.ones_like(mt_mean))
        expected_mt = torch.tensor([13.0 / 3.0, 10.0 / 3.0]) / mt_y.var()
        self.assertAllClose(standardized_mean_squared_error(mt_dist, mt_y), expected_mt)

    def test_negative_log_predictive_density_values(self):
        # Full covariance single-task: 1/N * 0.5 * (log det(2*pi*Sigma) + r^T Sigma^{-1} r)
        mean = torch.tensor([1.0, 2.0])
        covar = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
        test_y = torch.tensor([2.0, 1.5])
        dist = MultivariateNormal(mean, covar)
        residual = test_y - mean
        expected = (
            0.5
            * (torch.logdet(2.0 * math.pi * covar) + residual @ torch.linalg.solve(covar, residual))
            / test_y.shape[-1]
        )
        self.assertAllClose(negative_log_predictive_density(dist, test_y), expected)

        # Batched single-task (diagonal)
        b_mean = torch.tensor([[0.0, 1.0], [2.0, -1.0]])
        b_var = torch.tensor([[1.0, 4.0], [2.0, 2.0]])
        b_y = torch.tensor([[1.0, 3.0], [2.0, 1.0]])
        b_dist = self._make_single_task_dist(b_mean, b_var)
        expected_b = (0.5 * torch.log(2.0 * math.pi * b_var) + 0.5 * torch.square(b_y - b_mean) / b_var).mean(dim=-1)
        self.assertAllClose(negative_log_predictive_density(b_dist, b_y), expected_b)

        # Multitask (diagonal): log_prob sums over all n * t dims, divided by n
        mt_mean = torch.tensor([[0.0, 1.0], [1.0, 2.0], [-1.0, 0.0]])
        mt_var = torch.tensor([[1.0, 2.0], [2.0, 1.0], [4.0, 2.0]])
        mt_y = torch.tensor([[1.0, 1.0], [2.0, 0.0], [1.0, 2.0]])
        mt_dist = self._make_multitask_dist(mt_mean, mt_var)
        expected_mt = (
            (0.5 * torch.log(2.0 * math.pi * mt_var) + 0.5 * torch.square(mt_y - mt_mean) / mt_var)
            .sum(dim=-1)
            .mean(dim=-1)
        )
        self.assertAllClose(negative_log_predictive_density(mt_dist, mt_y), expected_mt)

    def test_mean_standardized_log_loss_values(self):
        # Without train_y: marginal negative log loss averaged across combine_dim
        mean = torch.tensor([1.0, 2.0])
        covar = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
        test_y = torch.tensor([2.0, 1.5])
        dist = MultivariateNormal(mean, covar)
        marg_var = covar.diagonal()
        expected_no_train = (
            0.5 * torch.log(2.0 * math.pi * marg_var) + 0.5 * torch.square(test_y - mean) / marg_var
        ).mean(dim=-1)
        self.assertAllClose(mean_standardized_log_loss(dist, test_y), expected_no_train)

        # With train_y matching predictive mean and variance -> MSLL must be 0
        train_y = torch.tensor([0.0, 2.0, 4.0])  # mean=2.0, var=4.0
        trivial_mean = torch.full((3,), 2.0)
        trivial_var = torch.full((3,), 4.0)
        trivial_dist = self._make_single_task_dist(trivial_mean, trivial_var)
        sample_test_y = torch.tensor([1.0, 2.0, 5.0])
        self.assertAllClose(
            mean_standardized_log_loss(trivial_dist, sample_test_y, train_y=train_y),
            torch.tensor(0.0),
        )

        # With train_y differing from predictive model (batched single-task)
        b_mean = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        b_var = torch.tensor([[0.5, 0.5, 0.5], [2.0, 2.0, 2.0]])
        b_test_y = torch.tensor([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
        b_train_y = torch.tensor([0.0, 2.0, 4.0])
        b_dist = self._make_single_task_dist(b_mean, b_var)
        data_mean = b_train_y.mean(dim=-1)
        data_var = b_train_y.var()
        expected_b = (0.5 * torch.log(2.0 * math.pi * b_var) + 0.5 * torch.square(b_test_y - b_mean) / b_var).mean(
            dim=-1
        ) - (0.5 * torch.log(2.0 * math.pi * data_var) + 0.5 * torch.square(b_test_y - data_mean) / data_var).mean(
            dim=-1
        )
        self.assertAllClose(mean_standardized_log_loss(b_dist, b_test_y, train_y=b_train_y), expected_b)

        # Multitask with train_y
        mt_mean = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
        mt_var = torch.tensor([[0.5, 1.0], [0.5, 1.0], [0.5, 1.0]])
        mt_test_y = torch.tensor([[1.0, 0.5], [2.5, 1.0], [2.5, 2.5]])
        mt_train_y = torch.tensor([[0.0, 0.0], [2.0, 1.0], [4.0, 2.0]])
        mt_dist = self._make_multitask_dist(mt_mean, mt_var)
        mt_data_mean = mt_train_y.mean(dim=-2)
        mt_data_var = mt_train_y.var()
        expected_mt = (0.5 * torch.log(2.0 * math.pi * mt_var) + 0.5 * torch.square(mt_test_y - mt_mean) / mt_var).mean(
            dim=-2
        ) - (
            0.5 * torch.log(2.0 * math.pi * mt_data_var) + 0.5 * torch.square(mt_test_y - mt_data_mean) / mt_data_var
        ).mean(
            dim=-2
        )
        self.assertAllClose(mean_standardized_log_loss(mt_dist, mt_test_y, train_y=mt_train_y), expected_mt)

    def test_quantile_coverage_error_values(self):
        mean = torch.zeros(4)
        dist = self._make_single_task_dist(mean, torch.ones(4))

        # 100% coverage inside 95% interval -> |1.0 - 0.95| = 0.05
        self.assertAllClose(
            quantile_coverage_error(dist, torch.zeros(4), quantile=95.0),
            torch.tensor(0.05),
        )
        # 0% coverage inside 95% interval -> |0.0 - 0.95| = 0.95
        self.assertAllClose(
            quantile_coverage_error(dist, torch.full((4,), 10.0), quantile=95.0),
            torch.tensor(0.95),
        )
        # Exact 50% coverage inside 50% interval (z_0.75 ~ 0.6745) -> |0.5 - 0.5| = 0.0
        partial_y = torch.tensor([0.0, 0.0, 2.0, -2.0])
        self.assertAllClose(
            quantile_coverage_error(dist, partial_y, quantile=50.0),
            torch.tensor(0.0),
        )

        # Multitask: task 0 has 3/4 inside 50% interval (err 0.25), task 1 has 1/4 inside (err 0.25)
        mt_mean = torch.zeros(4, 2)
        mt_dist = self._make_multitask_dist(mt_mean, torch.ones(4, 2))
        mt_y = torch.tensor([[0.0, 0.0], [0.0, 2.0], [0.0, -2.0], [2.0, 3.0]])
        self.assertAllClose(
            quantile_coverage_error(mt_dist, mt_y, quantile=50.0),
            torch.tensor([0.25, 0.25]),
        )

        # Boundary invalid quantiles
        for bad_quantile in (0.0, 100.0):
            with self.assertRaises(NotImplementedError):
                quantile_coverage_error(dist, torch.zeros(4), quantile=bad_quantile)
