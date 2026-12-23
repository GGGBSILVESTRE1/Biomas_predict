import numpy as np
import pandas as pd
import pytest

TARGETS = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]


@pytest.fixture
def raw_df() -> pd.DataFrame:
    """Imita o train.csv: 60 fotos de 12 coletas, uma linha por alvo."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        collection = i % 12
        height = float(rng.uniform(1, 30))
        for target in TARGETS:
            rows.append(
                {
                    "image_path": f"train/ID{i:03d}.jpg",
                    "Sampling_Date": f"2015/{collection + 1}/4",
                    "State": ["Tas", "Vic", "NSW"][collection % 3],
                    "Species": f"Especie_{collection % 4}",
                    "Pre_GSHH_NDVI": float(rng.uniform(0.3, 0.9)),
                    "Height_Ave_cm": height,
                    "target_name": target,
                    "target": 2 * height + float(rng.normal()),
                }
            )
    df = pd.DataFrame(rows)
    df["Pre_GSHH_NDVI"] = df.groupby("image_path")["Pre_GSHH_NDVI"].transform("first")
    return df
