import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class BiomassDataset(Dataset):
    def __init__(self, df_encoded, img_dir, feature_cols, target_cols, transform=None):
        self.df = df_encoded
        self.img_dir = img_dir
        self.transform = transform
        self.feature_cols = feature_cols
        self.target_cols = target_cols

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.df.iloc[idx]["image_path"])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        features = torch.tensor(
            self.df.iloc[idx][self.feature_cols].values.astype(np.float32)
        )
        label = torch.tensor(self.df.iloc[idx][self.target_cols], dtype=torch.float32)
        return image, features, label
