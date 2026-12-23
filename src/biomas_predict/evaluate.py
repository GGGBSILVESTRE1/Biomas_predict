"""Métricas e comparação, iguais para todos os modelos.

Cada modelo salva suas previsões fora da amostra em data/processed. Este módulo
lê esses arquivos e monta a tabela: uv run python -m biomas_predict.evaluate
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from biomas_predict.config import PROCESSED_DIR, TARGET

PREFIX = "previsoes_"


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def predictions_frame(
    df: pd.DataFrame, idx: np.ndarray, fold: int, y_pred: np.ndarray
) -> pd.DataFrame:
    part = df.iloc[idx]
    return pd.DataFrame(
        {
            "image_path": part["image_path"].to_numpy(),
            "fold": fold,
            "real": part[TARGET].to_numpy(),
            "previsto": y_pred,
        }
    )


def save_predictions(
    parts: list[pd.DataFrame], name: str, out_dir: Path = PROCESSED_DIR
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{PREFIX}{name}.csv"
    pd.concat(parts).sort_values("image_path").to_csv(path, index=False)
    return path


def compare(out_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """RMSE, MAE e R² com todas as fotos juntas, e a variação do RMSE por fold."""
    rows = {}
    reference = None
    for path in sorted(out_dir.glob(f"{PREFIX}*.csv")):
        preds = pd.read_csv(path)
        keys = preds[["image_path", "fold"]]
        if reference is None:
            reference = keys
        elif not keys.equals(reference):
            raise ValueError(f"{path.name} usa fotos ou folds diferentes dos demais")
        by_fold = [
            root_mean_squared_error(part["real"], part["previsto"])
            for _, part in preds.groupby("fold")
        ]
        rows[path.stem.removeprefix(PREFIX)] = {
            **compute_metrics(preds["real"], preds["previsto"]),
            "RMSE por fold (média)": np.mean(by_fold),
            "RMSE por fold (desvio)": np.std(by_fold, ddof=1),
        }
    if not rows:
        raise FileNotFoundError(
            f"Nenhuma previsão em {out_dir}. Rode a baseline antes."
        )
    return pd.DataFrame(rows).T.sort_values("RMSE")


if __name__ == "__main__":
    print(compare().round(3).to_string())
