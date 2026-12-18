"""Check the public code without access to the experimental datasets."""

import math
import unittest
from io import BytesIO

import numpy as np
import torch
from scipy.io import savemat

from dtdcl.data.matlab import make_loaders
from dtdcl.engine.evaluation import evaluate_target
from dtdcl.losses.contrastive import SupervisedContrastiveLoss, select_contrastive_batch
from dtdcl.losses.entropy import target_entropy


def mat_buffer(fields):
    stream = BytesIO()
    savemat(stream, fields)
    stream.seek(0)
    return stream


class TestComponents(unittest.TestCase):
    def test_loader_does_not_require_target_train_labels(self):
        source = mat_buffer({
            "train": np.zeros((4, 1024)), "label_train": np.array([[0, 1, 2, 3]]),
        })
        target = mat_buffer({
            "train": np.ones((4, 1024)), "test": np.full((5, 1024), 2),
            "label_test": np.array([[0, 0, 0, 0, 1]]),
        })
        _, target_train, target_test = make_loaders(source, target, batch_size=2)
        self.assertEqual(len(next(iter(target_train))), 1)
        self.assertEqual([len(images) for images, _ in target_test], [2, 2, 1])
        self.assertTrue(torch.all(target_test.dataset.tensors[0] == 2))

        class FirstClassModel(torch.nn.Module):
            def forward(self, images):
                return torch.zeros(len(images), 5), None, None

        model = FirstClassModel()
        self.assertEqual(evaluate_target(model, target_test, torch.device("cpu")), (4, 5))
        self.assertFalse(model.training)

    def test_pseudo_label_confidence_and_count_are_strict(self):
        source = torch.zeros(2, 64)
        labels = torch.tensor([0, 1])
        target = torch.ones(12, 64)
        probabilities = torch.tensor([[0.95, 0.05]] * 10 + [[0.90, 0.10], [0.70, 0.30]])
        selection = select_contrastive_batch(source, labels, target, probabilities, 0.90, 10)
        self.assertEqual((len(selection[0]), selection[2]), (2, 10))
        probabilities[-1] = torch.tensor([0.05, 0.95])
        selection = select_contrastive_batch(source, labels, target, probabilities, 0.90, 10)
        self.assertEqual((len(selection[0]), selection[2]), (13, 11))
        self.assertEqual(selection[1][-1].item(), 1)

    def test_losses_match_simple_reference_values(self):
        uniform = torch.log_softmax(torch.zeros(3, 5), dim=1)
        self.assertAlmostEqual(target_entropy(uniform).item(), math.log(5), places=6)
        loss = SupervisedContrastiveLoss(temperature=0.05)
        embeddings = torch.ones(4, 1)
        self.assertAlmostEqual(loss(embeddings, torch.tensor([0, 0, 1, 1])).item(),
                               math.log(3 + 1e-6), places=6)
        self.assertEqual(loss(embeddings, torch.arange(4)).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
