"""
Metryki i podział danych — odpowiedniki funkcji z sklearn.metrics
i sklearn.model_selection, napisane w czystym NumPy.
"""
from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np


def accuracy_score(y_true, y_pred) -> float:
    """Ułamek poprawnych predykcji, np. 0.95 = 95% trafień."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true i y_pred muszą mieć ten sam kształt")
    if y_true.size == 0:
        raise ValueError("Puste wektory")
    # y_true == y_pred daje wektor True/False; średnia z bool = odsetek True.
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """
    Wiersze = klasa prawdziwa, kolumny = klasa przewidziana (konwencja sklearn).

    Na przekątnej są trafienia; cm[i, j] poza przekątną = ile próbek klasy i
    model pomylił z klasą j (np. versicolor wzięty za virginica).
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        # Bez podanych etykiet bierzemy wszystkie, które wystąpiły gdziekolwiek.
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    # Słownik etykieta -> numer wiersza/kolumny, np. {"setosa": 0, "versicolor": 1, ...}
    index = {lab: i for i, lab in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[index[t], index[p]] += 1
    return cm


def train_test_split(
    X, y, test_size: float = 0.25, stratify: bool = True, random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Podział na zbiór treningowy i testowy. Przy stratify=True proporcje klas
    są zachowane w obu częściach (ważne przy małym zbiorze jak Iris).

    Zwraca (X_train, X_test, y_train, y_test) — ta sama kolejność co w sklearn.
    """
    X, y = np.asarray(X), np.asarray(y)
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size musi być w (0, 1)")
    rng = np.random.default_rng(random_state)

    if stratify:
        # Losujemy test OSOBNO z każdej klasy: np. test_size=0.2 i 50 próbek
        # na klasę -> po 10 z każdej klasy do testu.
        test_idx = []
        for c in np.unique(y):
            idx_c = rng.permutation(np.flatnonzero(y == c))   # indeksy próbek klasy c, przetasowane
            n_test_c = int(round(test_size * len(idx_c)))
            test_idx.append(idx_c[:n_test_c])
        test_idx = np.concatenate(test_idx)
    else:
        perm = rng.permutation(len(y))
        test_idx = perm[: int(round(test_size * len(y)))]

    # Wszystko, co nie trafiło do testu, idzie do treningu.
    mask = np.zeros(len(y), dtype=bool)
    mask[test_idx] = True
    # Końcowe tasowanie, żeby próbki nie były ułożone klasami (najpierw same
    # setosy, potem versicolory...) — dla naszych modeli to bez znaczenia,
    # ale to dobra praktyka.
    train_idx = rng.permutation(np.flatnonzero(~mask))
    test_idx = rng.permutation(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def stratified_kfold(y, n_splits: int = 5, random_state: Optional[int] = None
                     ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """
    Generator par (train_idx, test_idx) dla stratyfikowanej walidacji krzyżowej.

    Dane dzielimy na n_splits części (foldów). W k-tej iteracji fold k jest
    testem, a pozostałe treningiem — każda próbka jest testowana dokładnie raz.
    Użycie:  for train_idx, test_idx in stratified_kfold(y, 5): ...
    """
    y = np.asarray(y)
    if n_splits < 2:
        raise ValueError("n_splits musi być >= 2")
    rng = np.random.default_rng(random_state)
    fold_of = np.empty(len(y), dtype=int)   # fold_of[i] = numer foldu próbki i
    for c in np.unique(y):
        idx_c = rng.permutation(np.flatnonzero(y == c))
        # Próbki klasy c dostają kolejno foldy 0,1,2,3,4,0,1,... — dzięki temu
        # każdy fold ma (prawie) tyle samo próbek każdej klasy.
        fold_of[idx_c] = np.arange(len(idx_c)) % n_splits   # rozdajemy "jak karty"
    for k in range(n_splits):
        # yield zamiast return: funkcja zwraca kolejne podziały "na żądanie" w pętli for.
        yield np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)
