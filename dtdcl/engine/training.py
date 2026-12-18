"""Joint DT-DCL training and epoch-level metric collection."""

import numpy as np
import torch
from torch import nn

from ..losses.contrastive import SupervisedContrastiveLoss, select_contrastive_batch
from ..losses.entropy import target_entropy
from ..models.network import DTDCLNetwork
from .evaluation import evaluate_target


LOSS_METRICS = (
    "total_loss", "classification_loss", "contrastive_weighted", "entropy_weighted",
    "contrastive_raw", "entropy_raw",
)


def train(config, loaders, device, seed, on_epoch):
    """Train from scratch and report every epoch, without test-based selection."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    source_train, target_train, target_test = loaders
    model = DTDCLNetwork().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    classification_criterion = nn.NLLLoss()
    contrastive_criterion = SupervisedContrastiveLoss(config.temperature)

    contrastive_weight = config.contrastive_weight if config.use_contrastive else 0.0
    entropy_weight = config.entropy_weight if config.use_entropy else 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        # Keep the target iterator and forward-pass order used by the original run.
        target_batches = iter(target_train)
        mask_counts = []
        totals = torch.zeros(len(LOSS_METRICS), device=device, dtype=torch.float64)

        for source_images, source_labels in source_train:
            source_images, source_labels = source_images.to(device), source_labels.to(device)
            try:
                (target_images,) = next(target_batches)
            except StopIteration:
                target_batches = iter(target_train)
                (target_images,) = next(target_batches)
            target_images = target_images.to(device)

            optimizer.zero_grad()
            source_log_probs, source_embeddings, _ = model(source_images)
            target_log_probs, target_embeddings, target_probs = model(target_images)
            classification = classification_criterion(source_log_probs, source_labels)

            contrastive = 0
            if config.use_contrastive:
                embeddings, labels, count = select_contrastive_batch(
                    source_embeddings, source_labels, target_embeddings, target_probs,
                    config.confidence_threshold, config.min_target_count,
                )
                mask_counts.append(count)
                contrastive = contrastive_criterion(embeddings, labels)
            entropy = target_entropy(target_log_probs) if config.use_entropy else 0
            total = classification + (contrastive_weight * contrastive) + (entropy_weight * entropy)
            total.backward()
            optimizer.step()

            cont = contrastive.detach() if config.use_contrastive else classification.new_zeros(())
            ent = entropy.detach() if config.use_entropy else classification.new_zeros(())
            totals += torch.stack((
                total.detach(), classification.detach(), contrastive_weight * cont, entropy_weight * ent, cont, ent,
            ))

        correct, samples = evaluate_target(model, target_test, device)
        accuracy = 100 * correct / samples
        losses = dict(zip(LOSS_METRICS, (totals / len(source_train)).tolist()))
        on_epoch(epoch, dict(losses, contrastive_weight=contrastive_weight, entropy_weight=entropy_weight,
                             test_accuracy=accuracy, test_samples=samples))
        if epoch % 20 == 0 or epoch == config.epochs:
            average_count = np.mean(mask_counts) if mask_counts else 0
            print(f"Epoch {epoch:3d} | Target test accuracy: {accuracy:5.2f}% "
                  f"| Mean confident target count: {average_count:.1f}")
