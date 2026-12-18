"""Shared source/target network used in the DT-DCL experiments."""

from torch import nn
from torch.nn import functional as F


class DTDCLNetwork(nn.Module):
    """Map 32 x 32 inputs to class predictions and normalized embeddings."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2),
            nn.Dropout2d(0.3),
        )
        self.feature_dim = 64 * 4 * 4
        self.projection_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256), nn.ReLU(True), nn.Linear(256, 64)
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 256), nn.BatchNorm1d(256),
            nn.ReLU(True), nn.Linear(256, 5)
        )

    def forward(self, inputs):
        features = self.encoder(inputs).view(-1, self.feature_dim)
        logits = self.classifier(features)
        log_probabilities = F.log_softmax(logits, dim=1)
        probabilities = F.softmax(logits, dim=1)
        embeddings = F.normalize(self.projection_head(features), p=2, dim=1)
        return log_probabilities, embeddings, probabilities
