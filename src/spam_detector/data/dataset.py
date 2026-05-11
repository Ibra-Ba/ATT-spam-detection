"""Chargement et split du dataset SMS spam."""
import pandas as pd
from sklearn.model_selection import train_test_split

from spam_detector.config import (
    DATA_FILE, LABEL_COL, TEXT_COL, POSITIVE_CLASS,
    TEST_SIZE, VAL_SIZE, RANDOM_SEED,
)


def load_raw(path=DATA_FILE) -> pd.DataFrame:
    """Charge spam.csv et renvoie un DataFrame propre avec colonnes label / text."""
    df = pd.read_csv(path, encoding="latin-1", usecols=[0, 1])
    df.columns = [LABEL_COL, TEXT_COL]
    df = df.dropna(subset=[TEXT_COL]).reset_index(drop=True)
    df["label_int"] = (df[LABEL_COL] == POSITIVE_CLASS).astype(int)
    return df


def get_splits(df: pd.DataFrame):
    """
    Retourne (X_train, X_val, X_test, y_train, y_val, y_test)
    avec split stratifié 80 / 10 / 10.
    """
    X, y = df[TEXT_COL].values, df["label_int"].values
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y,
        test_size=TEST_SIZE + VAL_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp,
        test_size=0.5,
        random_state=RANDOM_SEED,
        stratify=y_tmp,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
