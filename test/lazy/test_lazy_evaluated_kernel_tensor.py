#!/usr/bin/env python3

import math
import unittest
from unittest.mock import MagicMock, patch

import linear_operator
import torch
from linear_operator import to_dense
from linear_operator.test.linear_operator_test_case import LinearOperatorTestCase

import gpytorch


class TestLazyEvaluatedKernelTensorBatch(LinearOperatorTestCase, unittest.TestCase):
    seed = 0

    def create_linear_op(self):
        kern = gpytorch.kernels.RBFKernel()
        mat1 = torch.randn(2, 5, 6)
        mat2 = mat1.detach().clone()
        return kern(mat1, mat2)

    def evaluate_linear_op(self, lazy_tensor):
        with gpytorch.settings.lazily_evaluate_kernels(False):
            return to_dense(lazy_tensor.kernel(lazy_tensor.x1, lazy_tensor.x2))

    def _test_matmul(self, rhs):
        lazy_tensor = self.create_linear_op().requires_grad_(True)
        lazy_tensor_copy = lazy_tensor.clone().detach_().requires_grad_(True)
        evaluated = self.evaluate_linear_op(lazy_tensor_copy)
        rhs_evaluated = to_dense(rhs)

        res = lazy_tensor.matmul(rhs)
        actual = evaluated.matmul(rhs_evaluated)
        res_evaluated = to_dense(res)
        self.assertAllClose(res_evaluated, actual)

        grad = torch.randn_like(res_evaluated)
        res_evaluated.backward(gradient=grad)
        actual.backward(gradient=grad)
        for param, param_copy in zip(lazy_tensor.kernel.parameters(), lazy_tensor_copy.kernel.parameters()):
            self.assertAllClose(param.grad, param_copy.grad, rtol=1e-3)
        self.assertAllClose(
            lazy_tensor.x1.grad + lazy_tensor.x2.grad, lazy_tensor_copy.x1.grad + lazy_tensor_copy.x2.grad, rtol=1e-3
        )

    def _test_rmatmul(self, lhs):
        lazy_tensor = self.create_linear_op().requires_grad_(True)
        lazy_tensor_copy = lazy_tensor.clone().detach_().requires_grad_(True)
        evaluated = self.evaluate_linear_op(lazy_tensor_copy)

        res = lhs @ lazy_tensor
        actual = lhs @ evaluated
        self.assertAllClose(res, actual)

        grad = torch.randn_like(res)
        res.backward(gradient=grad)
        actual.backward(gradient=grad)
        for param, param_copy in zip(lazy_tensor.kernel.parameters(), lazy_tensor_copy.kernel.parameters()):
            self.assertAllClose(param.grad, param_copy.grad, rtol=1e-3)
        self.assertAllClose(
            lazy_tensor.x1.grad + lazy_tensor.x2.grad,
            lazy_tensor_copy.x1.grad + lazy_tensor_copy.x2.grad,
            rtol=1e-3,
            atol=1e-4,
        )

    def _test_inv_matmul(self, rhs, lhs=None, cholesky=False):
        lazy_tensor = self.create_linear_op().requires_grad_(True)
        lazy_tensor_copy = lazy_tensor.clone().detach_().requires_grad_(True)
        evaluated = self.evaluate_linear_op(lazy_tensor_copy)
        evaluated.register_hook(self._ensure_symmetric_grad)

        # Create a test right hand side and left hand side
        rhs.requires_grad_(True)
        rhs_copy = rhs.clone().detach().requires_grad_(True)
        if lhs is not None:
            lhs.requires_grad_(True)
            lhs_copy = lhs.clone().detach().requires_grad_(True)

        _wrapped_cg = MagicMock(wraps=linear_operator.utils.linear_cg)
        with patch("linear_operator.utils.linear_cg", new=_wrapped_cg) as linear_cg_mock:
            with gpytorch.settings.max_cholesky_size(math.inf if cholesky else 0), gpytorch.settings.cg_tolerance(1e-4):
                # Perform the inv_matmul
                if lhs is not None:
                    res = lazy_tensor.solve(rhs, lhs)
                    actual = lhs_copy @ evaluated.inverse() @ rhs_copy
                else:
                    res = lazy_tensor.solve(rhs)
                    actual = evaluated.inverse().matmul(rhs_copy)
                self.assertAllClose(res, actual, rtol=0.02, atol=1e-5)

                # Perform backward pass
                grad = torch.randn_like(res)
                res.backward(gradient=grad)
                actual.backward(gradient=grad)
                for param, param_copy in zip(lazy_tensor.kernel.parameters(), lazy_tensor_copy.kernel.parameters()):
                    self.assertAllClose(param.grad, param_copy.grad, rtol=1e-3)
                self.assertAllClose(
                    lazy_tensor.x1.grad + lazy_tensor.x2.grad,
                    lazy_tensor_copy.x1.grad + lazy_tensor_copy.x2.grad,
                    rtol=1e-3,
                )
                self.assertAllClose(rhs.grad, rhs_copy.grad, rtol=0.03, atol=1e-5)
                if lhs is not None:
                    self.assertAllClose(lhs.grad, lhs_copy.grad, rtol=0.03, atol=1e-5)

            # Determine if we've called CG or not
            if not cholesky and self.__class__.should_call_cg:
                self.assertTrue(linear_cg_mock.called)
            else:
                self.assertFalse(linear_cg_mock.called)

    def test_getitem_sub_kernel_with_fewer_batch_dims(self):
        base_kernel = gpytorch.kernels.RBFKernel(batch_shape=torch.Size([2]), active_dims=[0, 2])
        base_kernel.lengthscale = torch.tensor([0.3, 2.0]).view(2, 1, 1)
        scale_kernel = gpytorch.kernels.ScaleKernel(base_kernel, batch_shape=torch.Size([3, 2]))
        scale_kernel.outputscale = torch.arange(1.0, 7.0).view(3, 2)
        x = torch.rand(3, 2, 4, 3)
        mask = torch.tensor([True, False, True])
        for kernel in (scale_kernel, scale_kernel + base_kernel, scale_kernel * base_kernel):
            evaluated = kernel(x).to_dense()
            for index in (0, (slice(None), 1), (1, 1), (slice(1, None),), mask):
                with self.subTest(kernel=type(kernel).__name__, index=index):
                    self.assertAllClose(kernel(x)[index].to_dense(), evaluated[index])
                    self.assertAllClose(kernel[index](x[index]).to_dense(), evaluated[index])
            with self.subTest(kernel=type(kernel).__name__, index="ellipsis"):
                self.assertAllClose(kernel[..., 0](x[:, 0]).to_dense(), evaluated[:, 0])

    def test_batch_getitem(self):
        """Indexing was wrong when the kernel had more batch dimensions than the
        data"""
        x1 = torch.randn(5, 6)
        x2 = torch.randn(5, 6)
        kern = gpytorch.kernels.RBFKernel(batch_shape=torch.Size([2]))
        k = kern(x1, x2)
        self.assertEqual(k.size(), torch.Size([2, 5, 5]))
        self.assertEqual(k[..., :4, :3].size(), torch.Size([2, 4, 3]))

    def test_batch_getitem_kernel_with_fewer_batch_dims(self):
        """Indexing was wrong when the data had more batch dimensions than the
        kernel"""
        kern = gpytorch.kernels.RBFKernel(batch_shape=torch.Size([2]))
        kern.lengthscale = torch.tensor([[[0.3]], [[2.0]]])
        for num_data in (2, 4):  # with 2 data points, the results used to be wrong without an error
            k = kern(torch.randn(5, 2, num_data, 1))
            evaluated = k.to_dense()
            for index in ((slice(None), 0), (slice(None), 1), (slice(1, 3), 0), (2, 1)):
                self.assertAllClose(k[index].to_dense(), evaluated[index])
        self.assertEqual(k.size(), torch.Size([5, 2, 4, 4]))
        # Tensor indices of the kernel batch dimension that are 0 (or 1) everywhere
        index = (torch.arange(3), torch.zeros(3, dtype=torch.long), torch.arange(3), torch.arange(3))
        self.assertAllClose(k.unsqueeze(1)[index[0], 0, index[1], index[2], index[3]], evaluated[index])
        self.assertAllClose(k.unsqueeze(0)[0, index[0], index[1]].to_dense(), evaluated[index[0], index[1]])
        # The kernel itself cannot be indexed with more indices than batch dimensions
        with self.assertRaisesRegex(IndexError, "Too many indices"):
            kern[:, 0]
        with self.assertRaisesRegex(IndexError, "Too many indices"):
            kern[..., 0, 0]
        with self.assertRaisesRegex(IndexError, "single ellipsis"):
            kern[..., ...]
        # Ellipsis on a multi-batch kernel indexes batch dimensions rather than trailing parameter dimensions
        kern2 = gpytorch.kernels.RBFKernel(batch_shape=torch.Size([2, 3]))
        kern2.lengthscale = torch.linspace(0.2, 1.2, 6).view(2, 3, 1, 1)
        x_multi = torch.randn(2, 3, 4, 1)
        sub_kern = kern2[..., 1]
        self.assertEqual(sub_kern.batch_shape, torch.Size([2]))
        self.assertEqual(sub_kern.raw_lengthscale.shape, torch.Size([2, 1, 1]))
        self.assertAllClose(sub_kern(x_multi[:, 1]).to_dense(), kern2(x_multi).to_dense()[:, 1])

    def test_batch_getitem_multioutput(self):
        """Ensure slicing is efficient when using a multioutput kernel"""
        x1 = torch.randn(5, 6)
        x2 = torch.randn(5, 6)
        kern = gpytorch.kernels.RBFKernelGrad(batch_shape=torch.Size([2]))
        k = kern(x1, x2)
        k.evaluate_kernel = MagicMock(name="evaluate_kernel")
        k_sliced = k[..., :7, :14]
        self.assertFalse(k.evaluate_kernel.called)
        self.assertEqual(k.size(), torch.Size([2, 35, 35]))
        self.assertEqual(k_sliced.size(), torch.Size([2, 7, 14]))

    def test_getitem_tensor_index(self):
        # Not supported a.t.m. with LazyEvaluatedKernelTensors
        pass

    def test_bilinear_derivative(self):
        pass

    def test_t_matmul_matrix(self):
        pass

    def test_half(self):
        # many transform operations aren't supported in half so we overwrite
        # this test
        lazy_tensor = self.create_linear_op()
        lazy_tensor.kernel.raw_lengthscale_constraint.transform = lambda x: x + 0.1
        self._test_half(lazy_tensor)

    def test_grad_state(self):
        k = gpytorch.kernels.RBFKernel()
        X = torch.randn(2, 3)
        X.requires_grad = True
        lazy_tensor = k(X)
        self.assertTrue(lazy_tensor.to_dense().requires_grad)
        with torch.no_grad():
            lazy_tensor = k(X)
        self.assertFalse(lazy_tensor.to_dense().requires_grad)


class TestLazyEvaluatedKernelTensorMultitaskBatch(TestLazyEvaluatedKernelTensorBatch):
    seed = 0
    skip_slq_tests = True  # we skip these because of the kronecker structure

    def create_linear_op(self):
        kern = gpytorch.kernels.MultitaskKernel(gpytorch.kernels.RBFKernel(), num_tasks=3, rank=2)
        mat1 = torch.randn(2, 5, 6)
        mat2 = mat1.detach().clone()
        return kern(mat1, mat2)

    def test_inv_matmul_matrix_with_checkpointing(self):
        pass

    def test_half(self):
        # many transform operations aren't supported in half so we overwrite
        # this test
        lazy_tensor = self.create_linear_op()
        lazy_tensor.kernel.data_covar_module.raw_lengthscale_constraint.transform = lambda x: x + 0.1
        self._test_half(lazy_tensor)


class TestLazyEvaluatedKernelTensorAdditive(TestLazyEvaluatedKernelTensorBatch):
    seed = 0

    def create_linear_op(self):
        kern = gpytorch.kernels.AdditiveStructureKernel(gpytorch.kernels.RBFKernel(), num_dims=6)
        mat1 = torch.randn(5, 6)
        mat2 = mat1.detach().clone()
        return kern(mat1, mat2)

    def evaluate_linear_op(self, lazy_tensor):
        res = to_dense(
            gpytorch.Module.__call__(
                lazy_tensor.kernel.base_kernel,
                lazy_tensor.x1.transpose(-1, -2).unsqueeze(-1),
                lazy_tensor.x2.transpose(-1, -2).unsqueeze(-1),
            )
        ).sum(0)
        return res

    def test_inv_matmul_matrix_with_checkpointing(self):
        pass

    def test_half(self):
        # many transform operations aren't supported in half so we overwrite
        # this test
        lazy_tensor = self.create_linear_op()
        lazy_tensor.kernel.base_kernel.raw_lengthscale_constraint.transform = lambda x: x + 0.1
        self._test_half(lazy_tensor)
