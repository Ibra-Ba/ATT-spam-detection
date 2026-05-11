"""Modèle baseline : TF-IDF + réseau dense PyTorch."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import Dataset, DataLoader

from spam_detector.config import (
    TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE,
    DENSE_BATCH_SIZE, DENSE_EPOCHS, DENSE_LR,
)


# ── Dataset ───────────────────────────────────────────────────────────────────

class TFIDFDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── Architecture ──────────────────────────────────────────────────────────────

class DenseClassifier(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_tfidf_and_dataloaders(X_train, X_val, X_test, y_train, y_val, y_test):
    """Vectorise et retourne (tfidf, train_dl, val_dl, test_dl)."""
    vec = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
    )
    Xtr = vec.fit_transform(X_train).toarray()
    Xva = vec.transform(X_val).toarray()
    Xte = vec.transform(X_test).toarray()

    train_dl = DataLoader(TFIDFDataset(Xtr, y_train), batch_size=DENSE_BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(TFIDFDataset(Xva, y_val),   batch_size=DENSE_BATCH_SIZE)
    test_dl  = DataLoader(TFIDFDataset(Xte, y_test),  batch_size=DENSE_BATCH_SIZE)
    return vec, train_dl, val_dl, test_dl
