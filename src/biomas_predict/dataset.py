"""Dataset com foto, atributos tabulares e alvo, e as transformações de imagem."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool) -> transforms.Compose:
    """O flip aleatório só entra no treino; a avaliação é determinística."""
    steps = [transforms.RandomHorizontalFlip()] if train else []
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
    return transforms.Compose(steps)


def load_images(paths: list[Path], size: int) -> list[Image.Image]:
    """Carrega as fotos já reduzidas, para não decodificar o JPG a cada época."""
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(
                transforms.functional.resize(image.convert("RGB"), [size] * 2)
            )
    return images


class BiomassDataset(Dataset):
    def __init__(
        self,
        images: list[Image.Image],
        features: np.ndarray,
        targets: np.ndarray,
        transform: transforms.Compose,
    ) -> None:
        if not len(images) == len(features) == len(targets):
            raise ValueError("images, features e targets têm tamanhos diferentes")
        self.images = images
        self.features = torch.tensor(np.asarray(features), dtype=torch.float32)
        self.targets = torch.tensor(np.asarray(targets), dtype=torch.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.transform(self.images[idx]), self.features[idx], self.targets[idx]
