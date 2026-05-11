"""Chargement et split du dataset SMS spam."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from spam_detector.config import RANDOM_SEED


def load_raw() -> pd.DataFrame:
    """Charge spam.csv depuis data/raw/ relatif à la racine du repo."""
    base_dir = Path(os.getcwd()).parent
    file_path = base_dir / "data" / "raw" / "spam.csv"
    df = pd.read_csv(file_path, encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "text"]
    df["label_int"] = (df["label"] == "spam").astype(int)
    return df


def get_splits(df: pd.DataFrame):
    """
    Retourne (X_train, X_val, X_test, y_train, y_val, y_test)
    avec split stratifié 80 / 10 / 10.
    """
    # to_numpy(dtype=...) évite les ChunkedArray pyarrow (pandas 2.x)
    X = df["text"].to_numpy(dtype=str)
    y = df["label_int"].to_numpy(dtype=int)

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=RANDOM_SEED, stratify=y_tmp,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
