"""
Wczytanie zbioru Iris z pliku CSV.

Iris to klasyczny zbiór: 150 kwiatów, po 50 z każdego z 3 gatunków
(setosa, versicolor, virginica). Każdy kwiat opisują 4 liczby (w cm):
długość i szerokość działki kielicha (sepal) oraz płatka (petal).
"""
from pathlib import Path

import numpy as np

# Ścieżka liczona względem tego pliku, a nie katalogu, z którego uruchamiamy
# Pythona — dzięki temu load_iris() działa niezależnie od bieżącego katalogu.
# __file__ = .../rf_scratch/data.py -> parent = rf_scratch/ -> parent = katalog projektu.
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "iris.csv"

# Nazwy kolumn w tej samej kolejności co w CSV (do wykresów).
FEATURE_NAMES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def load_iris(path=DATA_PATH):
    """Zwraca (X, y): X — float (150, 4), y — nazwy gatunków (150,)."""
    # skip_header=1 pomija wiersz z nagłówkami kolumn.
    # Kolumny 0..3 to cechy liczbowe -> macierz X typu float.
    X = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=range(4), dtype=float)
    # Kolumna 4 to nazwa gatunku -> wektor napisów. Nie zamieniamy go na liczby:
    # robi to samo drzewo/las w fit() (np.unique), więc model przyjmuje dowolne etykiety.
    y = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=4, dtype=str)
    return X, y
