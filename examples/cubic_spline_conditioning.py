import math

import numpy as np
import torch

from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import CubicSplineKernel, MaternKernel, RBFKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ZeroMean
from gpytorch.models import ExactGP

DEVICE = torch.device("cpu")
DTYPE = torch.float64
GRID = list(range(50, 501, 50))
TRAIN_SEED = 0
TEST_SEED = 1
N_TEST = 1000
NOISE = 1e-4
TARGET_CORR = 0.2
SOLVE_TOL = 1e-12
CHECK_TOL = 1e-6
DAGGER_THRESHOLD = 1e13
SPLINE_FACTOR = 1.0 / (1.0 - 0.1 ** (1.0 / 3.0))
RBF_FACTOR = 1.0 / math.sqrt(2.0 * math.log(5.0))


class ExactGPModel(ExactGP):
    def __init__(self, train_x, train_y, likelihood, covar_module):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ZeroMean()
        self.covar_module = covar_module

    def forward(self, x):
        return MultivariateNormal(self.mean_module(x), self.covar_module(x))


def forrester(x):
    return (6 * x - 2) ** 2 * torch.sin(12 * x - 4)


def latin_hypercube(n, seed):
    rng = np.random.default_rng(seed)
    strata = rng.permutation(n)
    return (strata + rng.random(n)) / n


def matern52_correlation(r):
    s = math.sqrt(5.0) * r
    return (1.0 + s + s * s / 3.0) * math.exp(-s)


def solve_matern_r(target, tol):
    lo, hi = 0.0, 10.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if matern52_correlation(mid) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def build_kernels(span):
    spline_ls = span * SPLINE_FACTOR
    rbf_ls = span * RBF_FACTOR
    matern_r = solve_matern_r(TARGET_CORR, SOLVE_TOL)
    assert abs(matern52_correlation(matern_r) - TARGET_CORR) <= CHECK_TOL
    matern_ls = span / matern_r
    return [
        ("CubicSplineKernel", CubicSplineKernel(), spline_ls),
        ("RBFKernel", RBFKernel(), rbf_ls),
        ("MaternKernel(nu=2.5)", MaternKernel(nu=2.5), matern_ls),
    ]


def library_correlation(kernel, distance):
    x = torch.tensor([[0.0], [distance]], dtype=DTYPE, device=DEVICE)
    with torch.no_grad():
        return kernel(x).to_dense()[0, 1].item()


def condition_number(kernel, x_train):
    with torch.no_grad():
        k = kernel(x_train).to_dense().cpu().numpy()
    return np.linalg.cond(k)


def held_out_rmse(kernel, x_train, y_train, x_test, y_test):
    y_mean = y_train.mean()
    likelihood = GaussianLikelihood()
    likelihood.noise_covar.initialize(noise=NOISE)
    model = ExactGPModel(x_train, y_train - y_mean, likelihood, kernel)
    model.requires_grad_(False)
    model.eval()
    try:
        with torch.no_grad():
            mean = model(x_test).mean + y_mean
    except Exception as exc:
        return None, " ".join(f"{type(exc).__name__}: {exc}".split())
    if not torch.isfinite(mean).all():
        return None, "posterior mean contains non-finite values"
    return torch.sqrt(((mean - y_test) ** 2).mean()).item(), None


def print_header():
    print("Conditioning benchmark: CubicSplineKernel vs RBFKernel vs MaternKernel(nu=2.5)")
    print("Test function: Forrester f(x) = (6x - 2)^2 sin(12x - 4) on [0, 1], noise-free targets")
    print(f"Grid: n = {GRID[0]}, {GRID[1]}, ..., {GRID[-1]} ({len(GRID)} values)")
    print(f"Training inputs: Latin hypercube on [0, 1], seed {TRAIN_SEED}, one stratified permutation per draw")
    print(f"Held-out inputs: Latin hypercube on [0, 1], seed {TEST_SEED}, {N_TEST} points, same for every n")
    print("Lengthscale rule: correlation 0.2 at distance = range, range = max - min of training inputs")
    print(f"  CubicSplineKernel: range / (1 - 0.1^(1/3)) = {SPLINE_FACTOR:.6f} x range")
    print(f"  RBFKernel: range / sqrt(2 ln 5) = {RBF_FACTOR:.6f} x range (the brief's 0.56 is a rounded value)")
    print("  MaternKernel(nu=2.5): solved by bisection on r = range / lengthscale in float64,")
    print(f"    tolerance {SOLVE_TOL:.0e} on r, asserted within {CHECK_TOL:.0e} of {TARGET_CORR}")
    print(f"Library check: kernel correlation at distance = range within {CHECK_TOL:.0e} of {TARGET_CORR} (asserted)")
    print("Outputscale: none (no ScaleKernel), so it is 1 by construction")
    print(f"Likelihood noise variance: {NOISE:.0e}, identical for all kernels, no jitter added")
    print("Targets: centred by the mean of the training targets; zero prior mean on centred targets;")
    print("  the mean is added back for predictions")
    print("Condition number: numpy.linalg.cond of the float64 training correlation matrix, no noise")
    eps = np.finfo(np.float64).eps
    print(
        f"\u2020 marks condition numbers at or above {DAGGER_THRESHOLD:.0e}, with about two reliable significant digits "
        "at best: relative error is roughly eps times the value, where eps = numpy.finfo(numpy.float64).eps. "
        f"At or above 1/eps (about {1 / eps:.1e}), the value carries no information about the matrix."
    )
    print("Held-out RMSE: exact GP posterior mean (latent), eval mode, fixed hyperparameters")
    print("Device: cpu, dtype: float64")
    print("No hyperparameters were fitted.")
    print()


def main():
    torch.set_default_dtype(DTYPE)
    print_header()

    x_test = torch.as_tensor(latin_hypercube(N_TEST, TEST_SEED), dtype=DTYPE, device=DEVICE)
    y_test = forrester(x_test)
    x_test = x_test.unsqueeze(-1)

    print("| n | kernel | lengthscale | condition number | held-out RMSE |")
    print("|---|---|---|---|---|")
    notes = []
    for n in GRID:
        x_np = latin_hypercube(n, TRAIN_SEED)
        span = float(x_np.max() - x_np.min())
        x_flat = torch.as_tensor(x_np, dtype=DTYPE, device=DEVICE)
        y_train = forrester(x_flat)
        x_train = x_flat.unsqueeze(-1)

        for name, kernel, lengthscale in build_kernels(span):
            kernel.initialize(lengthscale=lengthscale)
            kernel.requires_grad_(False)

            corr = library_correlation(kernel, span)
            assert abs(corr - TARGET_CORR) <= CHECK_TOL, (n, name, corr)

            cond = condition_number(kernel, x_train)
            rmse, note = held_out_rmse(kernel, x_train, y_train, x_test, y_test)
            rmse_text = f"{rmse:.6f}" if rmse is not None else "NaN"
            if note is not None:
                notes.append(f"note: n={n} {name}: RMSE is NaN because {note}")

            dagger = "\u2020" if cond >= DAGGER_THRESHOLD else ""
            print(f"| {n} | {name} | {lengthscale:.6f} | {cond:.6e}{dagger} | {rmse_text} |")

    print("\u2020 unresolved in float64: the digits shown are not established and do not estimate the true condition number.")
    for line in notes:
        print(line)


if __name__ == "__main__":
    main()
