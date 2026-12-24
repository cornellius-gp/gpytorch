#!/usr/bin/env python3

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .marginal_log_likelihood import MarginalLogLikelihood


class _ApproximateMarginalLogLikelihood(MarginalLogLikelihood, ABC):
    r"""
    An approximate marginal log likelihood (typically a bound) for approximate GP models.
    We expect that model is a :obj:`gpytorch.models.ApproximateGP`.

    Args:
        likelihood (:obj:`gpytorch.likelihoods.Likelihood`):
            The likelihood for the model
        model (:obj:`gpytorch.models.ApproximateGP`):
            The approximate GP model
        num_data (int):
            The total number of training data points (necessary for SGD)
        beta (float - default 1.):
            A multiplicative factor for the KL divergence term.
            Setting it to 1 (default) recovers true variational inference
            (as derived in `Scalable Variational Gaussian Process Classification`_).
            Setting it to anything less than 1 reduces the regularization effect of the model
            (similarly to what was proposed in `the beta-VAE paper`_).
        combine_terms (bool):
            Whether or not to sum the expected NLL with the KL terms (default True)
    """

    def __init__(self, likelihood, model, num_data, beta=1.0, combine_terms=True):
        super().__init__(likelihood, model)
        self.combine_terms = combine_terms
        self.num_data = num_data
        self.beta = beta

    @abstractmethod
    def _log_likelihood_term(self, approximate_dist_f, target, **kwargs):
        raise NotImplementedError

    def forward(self, approximate_dist_f, target, **kwargs):
        r"""
        Computes the Variational ELBO given :math:`q(\mathbf f)` and `\mathbf y`.
        Calling this function will call the likelihood's `expected_log_prob` function.

        Args:
            approximate_dist_f (:obj:`gpytorch.distributions.MultivariateNormal`):
                :math:`q(\mathbf f)` the outputs of the latent function (the :obj:`gpytorch.models.ApproximateGP`)
            target (`torch.Tensor`):
                :math:`\mathbf y` The target values

        Keyword Args:
            Additional arguments passed to the likelihood's `expected_log_prob` function.
        """
        # Get likelihood term and KL term
        num_batch = approximate_dist_f.event_shape[0]
        log_likelihood = self._log_likelihood_term(approximate_dist_f, target, **kwargs).div(num_batch)
        kl_divergence = self.model.variational_strategy.kl_divergence().mul(self.beta / self.num_data)

        # Add any additional registered loss terms
        added_loss = torch.zeros_like(log_likelihood)
        had_added_losses = False
        for added_loss_term in self.model.added_loss_terms():
            added_loss.add_(added_loss_term.loss())
            had_added_losses = True

        # Log prior term
        log_prior = torch.zeros_like(log_likelihood)
        batch_ndim = log_likelihood.ndim
        for name, module, prior, closure, _ in self.named_priors():
            prior_term = prior.log_prob(closure(module))
            # Reduce per batch only if the parameter is batched. A term with as many dimensions as the batch shape
            # may also come from a shared vector-valued parameter, so check the batch shape of its module.
            is_batched = prior_term.ndim > batch_ndim or getattr(module, "batch_shape", None) == log_likelihood.shape
            if (
                batch_ndim > 0
                and is_batched
                and prior_term.ndim >= batch_ndim
                and all(
                    s == l or s == 1 for s, l in zip(prior_term.shape[:batch_ndim], log_likelihood.shape, strict=True)
                )
            ):
                prior_term = prior_term.reshape(*prior_term.shape[:batch_ndim], -1).sum(dim=-1)
            else:
                prior_term = prior_term.sum()
            log_prior.add_(prior_term.div(self.num_data))

        if self.combine_terms:
            return log_likelihood - kl_divergence + log_prior - added_loss
        else:
            if had_added_losses:
                return log_likelihood, kl_divergence, log_prior, added_loss
            else:
                return log_likelihood, kl_divergence, log_prior
