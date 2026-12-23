"""Caminhos, colunas e hiperparâmetros usados por todos os modelos."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# BIOMAS_RAW_DIR permite usar os dados de outra pasta sem copiá-los.
RAW_DIR = Path(os.environ.get("BIOMAS_RAW_DIR", PROJECT_ROOT / "data" / "raw"))
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TARGET = "GDM_g"
NUMERIC_FEATURES = ["Pre_GSHH_NDVI", "height_log"]
CATEGORICAL_FEATURES = ["Species", "State", "Estacao"]

N_FOLDS = 5
SEED = 42


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 32
    learning_rate: float = 1e-3
    image_size: int = 224
    # Fração dos grupos de treino usada só para escolher a melhor época.
    selection_size: float = 0.15
