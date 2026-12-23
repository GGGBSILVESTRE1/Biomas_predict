import numpy as np
import pytest

from biomas_predict.baseline import build_baselines, cross_val_predictions
from biomas_predict.data import prepare_dataframe
from biomas_predict.evaluate import compare, compute_metrics, save_predictions
from biomas_predict.features import build_preprocessor


def test_metricas_conhecidas():
    metrics = compute_metrics(np.array([0.0, 2.0]), np.array([1.0, 1.0]))
    assert metrics == pytest.approx({"RMSE": 1.0, "MAE": 1.0, "R2": 0.0})


def test_escala_usa_so_o_treino_e_aceita_especie_nova(raw_df):
    df = prepare_dataframe(raw_df)
    is_test = df["Species"] == "Especie_0"
    preprocessor = build_preprocessor().fit(df[~is_test])
    train = preprocessor.transform(df[~is_test])
    test = preprocessor.transform(df[is_test])
    assert train["height_log"].mean() == pytest.approx(0)
    assert "Species_Especie_0" not in test.columns
    assert (test.filter(like="Species_") == 0).all().all()


def test_baselines_superam_a_media(raw_df, tmp_path):
    df = prepare_dataframe(raw_df)
    for name in build_baselines():
        save_predictions(cross_val_predictions(df, name), name, tmp_path)
    table = compare(tmp_path)
    assert table.loc["ridge", "RMSE"] < table.loc["media", "RMSE"]
    assert table.loc["lightgbm", "RMSE"] < table.loc["media", "RMSE"]


def test_compare_recusa_folds_diferentes(raw_df, tmp_path):
    df = prepare_dataframe(raw_df)
    parts = cross_val_predictions(df, "media")
    save_predictions(parts, "a", tmp_path)
    save_predictions([p.assign(fold=0) for p in parts], "b", tmp_path)
    with pytest.raises(ValueError, match="folds diferentes"):
        compare(tmp_path)
