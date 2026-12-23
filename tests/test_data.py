import numpy as np
import pandas as pd
import pytest

from biomas_predict.data import (
    iter_folds,
    load_data,
    mapear_estacao,
    prepare_dataframe,
    split_selection,
)


@pytest.mark.parametrize(
    ("month", "season"),
    [(1, "Verão"), (4, "Outono"), (7, "Inverno"), (10, "Primavera"), (12, "Verão")],
)
def test_estacao_do_hemisferio_sul(month, season):
    assert mapear_estacao(pd.Timestamp(2015, month, 1)) == season


def test_uma_linha_por_foto(raw_df):
    df = prepare_dataframe(raw_df)
    assert len(df) == raw_df["image_path"].nunique()
    assert df["image_path"].is_unique


def test_folds_nao_misturam_coletas_e_cobrem_tudo(raw_df):
    df = prepare_dataframe(raw_df)
    tested = []
    for _, train_idx, test_idx in iter_folds(df):
        fit_idx, selection_idx = split_selection(df, train_idx, 0.15)
        groups = [set(df["grupo"].iloc[i]) for i in (fit_idx, selection_idx, test_idx)]
        assert groups[0].isdisjoint(groups[1])
        assert groups[2].isdisjoint(groups[0] | groups[1])
        assert len(fit_idx) + len(selection_idx) == len(train_idx)
        tested.extend(test_idx)
    assert sorted(tested) == list(range(len(df)))


def test_folds_nao_dependem_da_ordem_do_csv(raw_df):
    a = prepare_dataframe(raw_df)
    b = prepare_dataframe(raw_df.sample(frac=1, random_state=1))
    for (_, _, test_a), (_, _, test_b) in zip(
        iter_folds(a), iter_folds(b), strict=True
    ):
        assert np.array_equal(a["image_path"][test_a], b["image_path"][test_b])


def test_csv_ausente_explica_o_que_fazer(tmp_path):
    with pytest.raises(FileNotFoundError, match="BIOMAS_RAW_DIR"):
        load_data(tmp_path / "train.csv")
