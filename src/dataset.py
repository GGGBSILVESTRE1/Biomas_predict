import os
import torch
from torch.utils.data import Dataset
from PIL import Image


class BiomassDataset(Dataset):
    def __init__(self, data_frame, img_dir, feature_cols, target_cols, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.data_frame = data_frame.reset_index(drop=True)
        self.feature_cols = feature_cols
        self.target_cols = target_cols

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        row = self.data_frame.iloc[idx]

        img_path = os.path.join(self.img_dir, row["image_path"])
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        features = torch.from_numpy(row[self.feature_cols].to_numpy(dtype="float32"))

        target = torch.tensor(row[self.target_cols], dtype=torch.float32)

        return image, features, target
