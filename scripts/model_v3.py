"""V3 architecture used in the Colab notebook."""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class FaceNetV3(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            self.block(3, 32),
            self.block(32, 64),
            self.block(64, 128),
            self.block(128, 256),
            nn.AdaptiveAvgPool2d((2, 2))
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256 * 2 * 2, 128),
            nn.BatchNorm1d(128)
        )
        self.classifier = nn.Linear(128, num_classes)

    def block(self, inputs, outputs):
        return nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, padding=1),
            nn.BatchNorm2d(outputs),
            nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1),
            nn.BatchNorm2d(outputs),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

    def forward(self, x, return_logits=False):
        x = self.embedding(self.features(x))
        embeddings = F.normalize(x, p=2, dim=1)
        if return_logits:
            return embeddings, self.classifier(x)
        return embeddings


def load_model(folder):
    folder = Path(folder)
    with open(folder / 'config_v3.json', encoding='utf-8') as f:
        config = json.load(f)

    if 'identification_threshold' not in config:
        raise ValueError('Use Final_V3.zip from Cell 19. The ID threshold is missing.')

    model = FaceNetV3(config['num_classes'])
    weights = torch.load(folder / 'model_v3.pth', map_location='cpu', weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    return model, config
