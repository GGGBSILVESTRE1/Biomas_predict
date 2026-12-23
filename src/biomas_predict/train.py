"""Treino da CNN híbrida com os mesmos folds das baselines.

Uso: uv run python -m biomas_predict.train --epochs 20
"""

import argparse
import copy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from biomas_predict.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    TARGET,
    TrainConfig,
)
from biomas_predict.data import iter_folds, load_data, split_selection
from biomas_predict.dataset import BiomassDataset, get_transforms, load_images
from biomas_predict.evaluate import (
    compare,
    compute_metrics,
    predictions_frame,
    save_predictions,
)
from biomas_predict.features import build_preprocessor
from biomas_predict.models import ModeloHibrido


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Treina uma época e retorna o MSE médio por foto."""
    model.train()
    criterion = nn.MSELoss()
    total = 0.0
    for images, features, labels in loader:
        images, features, labels = (
            images.to(device),
            features.to(device),
            labels.to(device),
        )
        optimizer.zero_grad()
        loss = criterion(model(images, features), labels)
        loss.backward()
        optimizer.step()
        # Pondera pelo tamanho do batch: o último costuma ser menor.
        total += loss.item() * len(labels)
    return total / len(loader.dataset)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = [
        model(images.to(device), features.to(device)).cpu()
        for images, features, _ in loader
    ]
    return torch.cat(outputs).numpy()


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    selection_loader: DataLoader,
    config: TrainConfig,
    device: torch.device,
) -> list[dict[str, float]]:
    """Treina e deixa no modelo os pesos da época com menor MSE de seleção."""
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    y_selection = selection_loader.dataset.targets.numpy()
    history = []
    best_mse, best_state = float("inf"), None

    for epoch in range(1, config.epochs + 1):
        train_mse = train_epoch(model, train_loader, optimizer, device)
        y_pred = predict(model, selection_loader, device)
        selection_mse = float(np.mean((y_pred - y_selection) ** 2))
        history.append(
            {"epoch": epoch, "train_mse": train_mse, "selection_mse": selection_mse}
        )
        print(
            f"  Época {epoch}/{config.epochs} | "
            f"Treino: {train_mse:.2f} | Seleção: {selection_mse:.2f}"
        )
        if selection_mse < best_mse:
            best_mse = selection_mse
            best_state = copy.deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("O treino divergiu: nenhuma época teve MSE válido.")
    model.load_state_dict(best_state)
    return history


def cross_validate(
    df: pd.DataFrame,
    config: TrainConfig,
    device: torch.device,
    pretrained: bool = True,
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    """Treina um modelo por fold; retorna previsões de teste e histórico."""
    print(f"Carregando {len(df)} fotos...")
    images = load_images([RAW_DIR / p for p in df["image_path"]], config.image_size)
    parts, histories = [], []
    MODELS_DIR.mkdir(exist_ok=True)

    for fold, train_idx, test_idx in iter_folds(df):
        set_seed(SEED + fold)
        fit_idx, selection_idx = split_selection(df, train_idx, config.selection_size)
        preprocessor = build_preprocessor().fit(df.iloc[fit_idx])

        def make_loader(
            idx: np.ndarray, train: bool, preprocessor=preprocessor
        ) -> DataLoader:
            part = df.iloc[idx]
            dataset = BiomassDataset(
                [images[i] for i in idx],
                preprocessor.transform(part).to_numpy(),
                part[TARGET].to_numpy(),
                get_transforms(train),
            )
            return DataLoader(dataset, batch_size=config.batch_size, shuffle=train)

        print(
            f"Fold {fold}: {len(fit_idx)} treino, "
            f"{len(selection_idx)} seleção, {len(test_idx)} teste"
        )
        n_features = len(preprocessor.get_feature_names_out())
        model = ModeloHibrido(n_features, pretrained=pretrained).to(device)
        history = fit(
            model,
            make_loader(fit_idx, train=True),
            make_loader(selection_idx, train=False),
            config,
            device,
        )
        histories.append(pd.DataFrame(history).assign(fold=fold))
        torch.save(model.state_dict(), MODELS_DIR / f"cnn_fold{fold}.pth")

        y_pred = predict(model, make_loader(test_idx, train=False), device)
        parts.append(predictions_frame(df, test_idx, fold, y_pred))
        metrics = compute_metrics(parts[-1]["real"], y_pred)
        print(f"  Teste: RMSE {metrics['RMSE']:.2f} | R² {metrics['R2']:.3f}")

    return parts, pd.concat(histories)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    args = parser.parse_args()

    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}")

    df = load_data(RAW_DIR / "train.csv")
    parts, history = cross_validate(df, config, device)
    save_predictions(parts, "cnn_hibrida")
    history.to_csv(PROCESSED_DIR / "historico_cnn.csv", index=False)
    print(compare().round(3).to_string())


if __name__ == "__main__":
    main()
