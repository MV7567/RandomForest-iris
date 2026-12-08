"""
Wczytywanie zbiorów danych z plików CSV (bez sklearn).

Dane w formacie CSV: pierwszy wiersz to nagłówek, a ostatnia kolumna to etykieta (tekst).
Pozostałe kolumny to cechy liczbowe.

Dostępne zbiory:
1. iris: 150 próbek, 4 cechy, 3 klasy (gatunki irysa).
2. breast_cancer: 569 próbek, 30 cech, 2 klasy 
(Breast Cancer Wisconsin Diagnostic: określamy czy 
guz jest złośliwy "malignant" albo łagodny "benign"). 
"""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATASETS = {
    "iris": DATA_DIR / "iris.csv",
    "breast_cancer": DATA_DIR / "breast_cancer.csv",
}
FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def load_csv(path):
    """Zwraca (X, y, feature_names): X — float (n, d), y — etykiety (n,), nazwy cech (d,)."""
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    n_features = len(header) - 1
    X = np.genfromtxt(path, delimiter=",", skip_header=1,
                      usecols=range(n_features), dtype=float)
    y = np.genfromtxt(path, delimiter=",", skip_header=1,
                      usecols=n_features, dtype=str)
    return X, y, header[:n_features]


def load_dataset(name: str):
    """Wczytuje zbiór po nazwie. Zwraca (X, y, feature_names)."""
    if name not in DATASETS:
        raise ValueError(f"Nieznany zbiór {name!r}. Dostępne: {list(DATASETS)}")
    return load_csv(DATASETS[name])


def load_iris(path=DATASETS["iris"]):
    """Zwraca (X, y): X — float (150, 4), y — nazwy gatunków (150,)."""
    X, y, _ = load_csv(path)
    return X, y


def load_breast_cancer(path=DATASETS["breast_cancer"]):
    """Zwraca (X, y): X — float (569, 30), y — 'malignant' / 'benign' (569,)."""
    X, y, _ = load_csv(path)
    return X, y
