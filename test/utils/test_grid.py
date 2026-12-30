#!/usr/bin/env python3

import unittest

import torch

import gpytorch


class TestGrid(unittest.TestCase):
    def test_scale_to_bounds(self):
        """ """
        x = torch.randn(100) * 50
        scale_module = gpytorch.utils.grid.ScaleToBounds(-1.0, 1.0)
        res = scale_module(x)
        self.assertGreater(res.min().item(), -1.0)
        self.assertLess(res.max().item(), 1.0)

    def test_choose_grid_size(self):
        """ """
        x = torch.randn(100)
        grid_size = gpytorch.utils.grid.choose_grid_size(x, ratio=2.0)
        self.assertEqual(grid_size, 200)

        x = torch.randn(100, 1)
        grid_size = gpytorch.utils.grid.choose_grid_size(x, ratio=2.0)
        self.assertEqual(grid_size, 200)

        x = torch.randn(10000, 2)
        grid_size = gpytorch.utils.grid.choose_grid_size(x, ratio=2.0)
        self.assertEqual(grid_size, 200)

        x = torch.randn(16, 10000, 4)
        grid_size = gpytorch.utils.grid.choose_grid_size(x, ratio=2.0)
        self.assertEqual(grid_size, 20)

    def test_choose_grid_size_without_kronecker_structure(self):
        """Sizes from both branches are ints that create_grid can consume."""
        train_inputs = torch.arange(16.0)
        for kronecker_structure in (True, False):
            grid_size = gpytorch.utils.grid.choose_grid_size(train_inputs, kronecker_structure=kronecker_structure)
            self.assertIsInstance(grid_size, int)
            self.assertEqual(grid_size, 16)
            grid = gpytorch.utils.grid.create_grid([grid_size], [(0.0, 1.0)])
            self.assertEqual(grid[0].numel(), grid_size)

        # 1.75 * 10 = 17.5 truncates to 17, the same int() convention as the Kronecker branch.
        train_inputs = torch.arange(10.0)
        for kronecker_structure in (True, False):
            grid_size = gpytorch.utils.grid.choose_grid_size(
                train_inputs, ratio=1.75, kronecker_structure=kronecker_structure
            )
            self.assertIsInstance(grid_size, int)
            self.assertEqual(grid_size, 17)
            grid = gpytorch.utils.grid.create_grid([grid_size], [(0.0, 1.0)])
            self.assertEqual(grid[0].numel(), grid_size)

        matrix_inputs = torch.randn(10, 3)
        grid_size = gpytorch.utils.grid.choose_grid_size(matrix_inputs, ratio=1.75, kronecker_structure=False)
        self.assertIsInstance(grid_size, int)
        self.assertEqual(grid_size, 17)
        grid = gpytorch.utils.grid.create_grid([grid_size], [(0.0, 1.0)])
        self.assertEqual(grid[0].numel(), grid_size)
