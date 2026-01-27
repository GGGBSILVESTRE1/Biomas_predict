import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def mapear_estacao(date):
    mes = date.month
    if mes in [12, 1, 2]:
        return "Verão"
    elif mes in [3, 4, 5]:
        return "Outono"
    elif mes in [6, 7, 8]:
        return "Inverno"
    else:
        return "Primavera"


def prepare_dataframe(df):
    df = df.copy()

    df = pivot_targets(df)

    df["Sampling_Date"] = pd.to_datetime(df["Sampling_Date"])
    df["Estacao"] = df["Sampling_Date"].apply(mapear_estacao)

    df["height_log"] = np.log1p(df["Height_Ave_cm"])

    scaler = StandardScaler()
    cols_para_escalar = ["Pre_GSHH_NDVI", "height_log"]
    df[cols_para_escalar] = scaler.fit_transform(df[cols_para_escalar])

    df_encoded = pd.get_dummies(
        df, columns=["Species", "State", "Estacao"], drop_first=False
    )

    features_cols = [
        col
        for col in df_encoded.columns
        if col.startswith("Species_")
        or col.startswith("State_")
        or col.startswith("Estacao_")
    ]
    features_cols += ["Pre_GSHH_NDVI", "height_log"]

    target_col = "GDM_g"

    return df_encoded, features_cols, target_col


def pivot_targets(df):
    metadata_cols = [
        "image_path",
        "Sampling_Date",
        "State",
        "Species",
        "Pre_GSHH_NDVI",
        "Height_Ave_cm",
    ]

    df_wide = df.pivot(
        index=metadata_cols, columns="target_name", values="target"
    ).reset_index()

    return df_wide
