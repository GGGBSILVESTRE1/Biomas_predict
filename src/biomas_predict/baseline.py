"""Modelos de comparação, só com dados tabulares.

Uso: uv run python -m biomas_predict.baseline
"""

import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline

from biomas_predict.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_DIR,
    SEED,
    TARGET,
)
from biomas_predict.data import iter_folds, load_data
from biomas_predict.evaluate import compare, predictions_frame, save_predictions
from biomas_predict.features import build_preprocessor


def build_baselines() -> dict[str, Pipeline]:
    """Hiperparâmetros fixos: ajustá-los nos mesmos folds inflaria o resultado."""
    regressors = {
        "media": DummyRegressor(strategy="mean"),
        "ridge": Ridge(alpha=1.0),
        # Taxa baixa e folhas pequenas, porque há menos de 300 fotos por treino.
        "lightgbm": LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            random_state=SEED,
            verbose=-1,
        ),
    }
    return {
        name: make_pipeline(build_preprocessor(), regressor)
        for name, regressor in regressors.items()
    }


def cross_val_predictions(df: pd.DataFrame, name: str) -> list[pd.DataFrame]:
    columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    parts = []
    for fold, train_idx, test_idx in iter_folds(df):
        model = build_baselines()[name]
        train = df.iloc[train_idx]
        model.fit(train[columns], train[TARGET])
        y_pred = model.predict(df.iloc[test_idx][columns])
        parts.append(predictions_frame(df, test_idx, fold, y_pred))
    return parts


def main() -> None:
    df = load_data(RAW_DIR / "train.csv")
    print(f"{len(df)} fotos em {df['grupo'].nunique()} coletas (data + estado)")
    for name in build_baselines():
        save_predictions(cross_val_predictions(df, name), name)
    print(compare().round(3).to_string())


if __name__ == "__main__":
    main()
