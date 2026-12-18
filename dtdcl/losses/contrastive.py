"""Supervised contrastive objective and target pseudo-label selection."""

import torch
from torch import nn


class SupervisedContrastiveLoss(nn.Module):
    """Average positive-pair log probabilities over anchors with positives."""

    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings, labels):
        device = embeddings.device
        batch_size = embeddings.shape[0]
        labels = labels.contiguous().view(-1, 1)
        positive_mask = torch.eq(labels, labels.T).float().to(device)

        logits = torch.div(torch.matmul(embeddings, embeddings.T), self.temperature)
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max.detach()

        nonself = torch.scatter(
            torch.ones_like(positive_mask), 1, torch.arange(batch_size).view(-1, 1).to(device), 0
        )
        positive_mask = positive_mask * nonself
        exp_logits = torch.exp(logits) * nonself
        log_probability = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)
        positive_counts = positive_mask.sum(1)
        valid = positive_counts > 0
        if not valid.any():
            return torch.tensor(0.0, requires_grad=True).to(device)

        mean_positive_log_probability = (
            positive_mask[valid] * log_probability[valid]
        ).sum(1) / positive_counts[valid]
        return -mean_positive_log_probability.mean()


def select_contrastive_batch(source_embeddings, source_labels, target_embeddings,
                             target_probabilities, confidence_threshold, min_target_count):
    """Use confident target samples only if their count exceeds the cutoff."""
    confidence, pseudo_labels = torch.max(target_probabilities, dim=1)
    mask = confidence > confidence_threshold
    count = mask.sum().item()
    if count > min_target_count:
        return (
            torch.cat([source_embeddings, target_embeddings[mask]], dim=0),
            torch.cat([source_labels, pseudo_labels[mask]], dim=0),
            count,
        )
    return source_embeddings, source_labels, count
