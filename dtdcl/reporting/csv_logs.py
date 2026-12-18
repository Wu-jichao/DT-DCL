"""Save per-seed observations and summarize final-epoch accuracy."""

import csv
from contextlib import contextmanager
from math import isclose, isfinite
from statistics import mean, stdev

from ..engine.training import LOSS_METRICS


METRICS = (*LOSS_METRICS, "contrastive_weight", "entropy_weight", "test_accuracy", "test_samples")
RUN_FIELDS = ("task", "target_file", "seed", "learning_rate", "epoch", *METRICS)


@contextmanager
def epoch_logger(path, config, target_name, test_size):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RUN_FIELDS)
        writer.writeheader()

        def record(seed, epoch, metrics):
            components = metrics["classification_loss"] + metrics["contrastive_weighted"] + metrics["entropy_weighted"]
            if (not all(isfinite(value) for value in metrics.values())
                    or metrics["test_samples"] != test_size
                    or not 0 <= metrics["test_accuracy"] <= 100
                    or not isclose(metrics["total_loss"], components, rel_tol=1e-6, abs_tol=1e-8)):
                raise ValueError(f"Invalid metrics for seed {seed}, epoch {epoch}")
            row = dict(task=config.task, target_file=target_name, seed=seed,
                       learning_rate=config.learning_rate, epoch=epoch, **metrics)
            writer.writerow(row)
            stream.flush()
            return row

        yield record


def write_final_summary(path, task, runs):
    accuracies = [run[-1]["test_accuracy"] for run in runs]
    row = dict(task=task, final_epoch=runs[0][-1]["epoch"], runs=len(accuracies),
               mean_accuracy_percent=mean(accuracies),
               sample_std_percentage_points=stdev(accuracies) if len(accuracies) > 1 else "")
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
