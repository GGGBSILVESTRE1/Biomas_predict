"""Arquitetura híbrida: ResNet18 para a foto e uma rede densa para os dados."""

import torch
from torch import nn
from torchvision import models


class ModeloHibrido(nn.Module):
    def __init__(self, n_features_tabulares: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.cnn = models.resnet18(weights=weights)
        self.cnn.fc = nn.Linear(self.cnn.fc.in_features, 128)

        self.tabular_net = nn.Sequential(
            nn.Linear(n_features_tabulares, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )
        self.regressor = nn.Sequential(
            nn.Linear(128 + 32, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, image: torch.Tensor, tabular_data: torch.Tensor) -> torch.Tensor:
        combined = torch.cat((self.cnn(image), self.tabular_net(tabular_data)), dim=1)
        return self.regressor(combined).squeeze(1)
