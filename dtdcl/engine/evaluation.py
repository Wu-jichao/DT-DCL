"""Evaluate the complete target test split without updating the model."""

import torch


def evaluate_target(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            log_probabilities, _, _ = model(images.to(device))
            correct += (log_probabilities.argmax(1) == labels.to(device)).sum().item()
            total += labels.size(0)
    return correct, total
