Exact GPs (Regression)
========================

Regression with a Gaussian noise model is the canonical example of Gaussian processes.
These examples will work for small to medium sized datasets (~2,000 data points).
All examples here use exact GP inference.

- `Simple GP Regression`_ is the basic tutorial for regression in GPyTorch.
- `Spectral Mixture Regression`_ extends on the previous example with a more complex kernel.
- `Cubic Spline Kernel Regression`_ fits a GP with the compactly supported ``CubicSplineKernel``, starting its lengthscale from a recipe.
- `Fully Bayesian GP Regression`_ demonstrates how to perform fully Bayesian inference by sampling the GP hyperparameters
  using NUTS. (This example requires Pyro to be installed).
- `Distributional GP Regression`_ is an example of how to take account of uncertainty in inputs.
- `Dirichlet Classification`_ is an example of how to perform regression on classification labels via an approximate
  likelihood.

.. toctree::
   :maxdepth: 1
   :hidden:

   Simple_GP_Regression.ipynb
   Spectral_Delta_GP_Regression.ipynb
   Spectral_Mixture_GP_Regression.ipynb
   Cubic_Spline_Kernel_GP_Regression.ipynb
   GP_Regression_Fully_Bayesian.ipynb
   GP_Regression_DistributionalKernel.ipynb
   GP_Regression_on_Classification_Labels.ipynb

.. _Simple GP Regression:
  ./Simple_GP_Regression.ipynb

.. _Spectral Mixture Regression:
  ./Spectral_Mixture_GP_Regression.ipynb

.. _Cubic Spline Kernel Regression:
  ./Cubic_Spline_Kernel_GP_Regression.ipynb

.. _Fully Bayesian GP Regression:
  ./GP_Regression_Fully_Bayesian.ipynb

.. _Distributional GP Regression:
  ./GP_Regression_DistributionalKernel.ipynb

.. _Dirichlet Classification:
  ./GP_Regression_on_Classification_Labels.ipynb
