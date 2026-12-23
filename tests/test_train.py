import numpy as np
import torch
from PIL import Image

from biomas_predict import train
from biomas_predict.config import TrainConfig
from biomas_predict.data import prepare_dataframe
from biomas_predict.dataset import get_transforms


def test_avaliacao_e_deterministica():
    pixels = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    transform = get_transforms(train=False)
    first = transform(image)
    assert all(torch.equal(transform(image), first) for _ in range(10))


def test_treino_completo_com_fotos_sinteticas(raw_df, tmp_path, monkeypatch):
    df = prepare_dataframe(raw_df)
    (tmp_path / "train").mkdir()
    for path in df["image_path"]:
        Image.new("RGB", (64, 32), "green").save(tmp_path / path)
    monkeypatch.setattr(train, "RAW_DIR", tmp_path)
    monkeypatch.setattr(train, "MODELS_DIR", tmp_path / "models")

    config = TrainConfig(epochs=1, batch_size=16, image_size=32)
    parts, history = train.cross_validate(
        df, config, torch.device("cpu"), pretrained=False
    )

    assert sum(len(p) for p in parts) == len(df)
    assert all(np.isfinite(p["previsto"]).all() for p in parts)
    assert len(history) == 5
    assert len(list((tmp_path / "models").glob("*.pth"))) == 5
