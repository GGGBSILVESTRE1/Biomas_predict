"""Leitura do CSV, uma linha por foto, e divisão em folds por coleta."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from biomas_predict.config import N_FOLDS, SEED

METADATA_COLS = [
    "image_path",
    "Sampling_Date",
    "State",
    "Species",
    "Pre_GSHH_NDVI",
    "Height_Ave_cm",
]


def mapear_estacao(date: pd.Timestamp) -> str:
    """Estação do ano no hemisfério sul (os dados são da Austrália)."""
    if date.month in (12, 1, 2):
        return "Verão"
    if date.month in (3, 4, 5):
        return "Outono"
    if date.month in (6, 7, 8):
        return "Inverno"
    return "Primavera"


def pivot_targets(df: pd.DataFrame) -> pd.DataFrame:
    """O CSV traz uma linha por alvo; aqui cada foto vira uma linha só."""
    return df.pivot(
        index=METADATA_COLS, columns="target_name", values="target"
    ).reset_index()


def prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Só transformações linha a linha.

    Escala e one-hot aprendem com os dados, então ficam em features.py e são
    ajustados apenas no treino de cada fold.
    """
    df = pivot_targets(df)
    df["Sampling_Date"] = pd.to_datetime(df["Sampling_Date"])
    df["Estacao"] = df["Sampling_Date"].apply(mapear_estacao)
    df["height_log"] = np.log1p(df["Height_Ave_cm"])
    df["grupo"] = df["Sampling_Date"].dt.strftime("%Y-%m-%d") + "_" + df["State"]
    # Ordem fixa: os folds dependem dela e precisam ser iguais em todo modelo.
    return df.sort_values("image_path").reset_index(drop=True)


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} não encontrado. Baixe os dados da competição para "
            "data/raw ou defina a variável BIOMAS_RAW_DIR."
        )
    return prepare_dataframe(pd.read_csv(csv_path))


def iter_folds(
    df: pd.DataFrame, n_folds: int = N_FOLDS
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Gera (fold, treino, teste) sem repetir data + estado nos dois lados."""
    splitter = GroupKFold(n_splits=n_folds)
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(df, groups=df["grupo"])
    ):
        yield fold, train_idx, test_idx


def split_selection(
    df: pd.DataFrame, train_idx: np.ndarray, size: float, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Separa grupos do treino para escolher a época sem olhar o teste."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed)
    groups = df["grupo"].iloc[train_idx]
    fit_pos, selection_pos = next(splitter.split(train_idx, groups=groups))
    return train_idx[fit_pos], train_idx[selection_pos]
