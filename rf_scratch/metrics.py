"""
Metryki i podział danych. Implementacja nie zależy od sklearn.
"""
from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np


def accuracy_score(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true i y_pred muszą mieć ten sam kształt")
    if y_true.size == 0:
        raise ValueError("Puste wektory")
    return float(np.mean(y_true == y_pred))


def confusion_matrix(y_true, y_pred, labels=None) -> np.ndarray:
    """Wiersze = klasa prawdziwa, kolumny = klasa przewidziana (konwencja sklearn)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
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
    """
    X, y = np.asarray(X), np.asarray(y)
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size musi być w (0, 1)")
    rng = np.random.default_rng(random_state)

    if stratify:
        test_idx = []
        for c in np.unique(y):
            idx_c = rng.permutation(np.flatnonzero(y == c))
            n_test_c = int(round(test_size * len(idx_c)))
            test_idx.append(idx_c[:n_test_c])
        test_idx = np.concatenate(test_idx)
    else:
        perm = rng.permutation(len(y))
        test_idx = perm[: int(round(test_size * len(y)))]

    mask = np.zeros(len(y), dtype=bool)
    mask[test_idx] = True
    train_idx = rng.permutation(np.flatnonzero(~mask))
    test_idx = rng.permutation(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def stratified_kfold(y, n_splits: int = 5, random_state: Optional[int] = None
                     ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Generator par (train_idx, test_idx) dla stratyfikowanej walidacji krzyżowej."""
    y = np.asarray(y)
    if n_splits < 2:
        raise ValueError("n_splits musi być >= 2")
    rng = np.random.default_rng(random_state)
    fold_of = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx_c = rng.permutation(np.flatnonzero(y == c))
        fold_of[idx_c] = np.arange(len(idx_c)) % n_splits # Rozdajemy jak w pokerze. ;)
    for k in range(n_splits):
        yield np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)
