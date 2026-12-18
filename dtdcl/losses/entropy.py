"""Target prediction entropy, evaluated on the entire target batch."""

import torch


def target_entropy(log_probabilities):
    """Compute mean Shannon entropy using natural logarithms."""
    return -torch.mean(torch.sum(torch.exp(log_probabilities) * log_probabilities, dim=1))
