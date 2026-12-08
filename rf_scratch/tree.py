"""
Do klasyfikacji używamy drzewa decyzyjnego CART ( napisane tylko z NumPy).

Zasada działania:

W każdym węźle szukamy takiego podziału "cecha j <= próg t", który najbardziej
zmniejszy nieczystość (Gini albo entropia).

Rekurencyjnie dzielimy dane, aż do zatrzymania (czysty węzeł, max_depth, za mało próbek...).

Liść przechowuje rozkład klas (prawdopodobieństwa), a nie samą etykietę.
Pozwala to uśrednić predict_proba (tzw. soft voting, patrz opis w forest.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

"""
Miary nieczystości przyjmują liczności klas o kształcie (..., n_classes),
więc działają zarówno dla jednego węzła, jak i dla wielu progów naraz.
"""

def gini(counts: np.ndarray) -> np.ndarray:
    """Gini = 1 - sum(p_k^2)."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1.0)
    return 1.0 - np.sum(p * p, axis=-1)


def entropy(counts: np.ndarray) -> np.ndarray:
    """Entropia = -sum(p_k * log2 p_k), z konwencją 0 * log 0 = 0."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log2(p), 0.0)
    return -np.sum(p * logp, axis=-1)


CRITERIA = {"gini": gini, "entropy": entropy}


def resolve_max_features(max_features, n_features: int) -> int:
    """Zamienia parametr max_features na konkretną liczbę cech."""
    if max_features is None:
        k = n_features
    elif max_features == "sqrt":
        k = int(np.sqrt(n_features))
    elif max_features == "log2":
        k = int(np.log2(n_features))
    elif isinstance(max_features, (int, np.integer)) and not isinstance(max_features, bool):
        k = int(max_features)
    elif isinstance(max_features, float):
        if not 0.0 < max_features <= 1.0:
            raise ValueError("max_features jako float musi być w przedziale (0, 1].")
        k = int(max_features * n_features)
    else:
        raise ValueError(f"Nieznana wartość max_features: {max_features!r}")
    if k < 1 or k > n_features:
        # sqrt/log2 dla małej liczby cech może dać 0. Dlatego zawsze bierzemy przynajmniej 1.
        k = min(max(k, 1), n_features)
    return k


@dataclass
class Node:
    """Węzeł drzewa. Liść ma feature == None."""
    value: np.ndarray # Rozkład klas w węźle (prawdopodobieństwa).
    n_samples: int
    impurity: float
    feature: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["Node"] = None # Próbki z x[feature] <= threshold.
    right: Optional["Node"] = None # Próbki z x[feature] > threshold.

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTreeClassifier:
    """
    Parametry (nazwy wzięte z nomenklatury scikit-learn, żeby łatwo porównać dwie implementacje):
        1. criterion : "gini" | "entropy",
        2. max_depth : maksymalna głębokość (None = bez limitu),
        3. min_samples_split : minimalna liczba próbek, żeby w ogóle próbować dzielić węzeł,
        4. min_samples_leaf : minimalna liczba próbek w każdym dziecku,
        5. max_features : ile losowych cech rozważać w KAŻDYM węźle,
            (None = wszystkie; w lesie zwykle "sqrt"),
        6. random_state : ziarno losowania cech.
    """

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features=None,
        random_state: Optional[int] = None,
    ):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.root_: Optional[Node] = None

    # API
    def fit(self, X, y) -> "DecisionTreeClassifier":
        X, y = self._check_X_y(X, y)
        # Etykiety mogą być dowolne (np. stringi) -> kodujemy na 0..K-1
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        return self._fit(X, y_enc, len(self.classes_))

    def predict_proba(self, X) -> np.ndarray:
        X = self._check_X(X)
        return np.array([self._leaf_for(x).value for x in X])

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_depth(self) -> int:
        self._check_fitted()
        return self._depth(self.root_)

    def get_n_leaves(self) -> int:
        self._check_fitted()
        return self._n_leaves(self.root_)

    # BUDOWA DRZEWA
    def _fit(self, X: np.ndarray, y_enc: np.ndarray, n_classes: int) -> "DecisionTreeClassifier":
        """
        Wersja fit dla już zakodowanych etykiet.
         
        Próbka bootstrap może nie zawierać którejś klasy, a my chcemy, żeby każde drzewo zwracało
        prawdopodobieństwa dla WSZYSTKICH klas w tej samej kolejności.

        """
        self._validate_params()
        if not hasattr(self, "classes_") or len(self.classes_) != n_classes:
            self.classes_ = np.arange(n_classes)
        self.n_classes_ = n_classes
        self.n_features_in_ = X.shape[1]
        self._k_features = resolve_max_features(self.max_features, self.n_features_in_)
        self._impurity_fn = CRITERIA[self.criterion]
        self._rng = np.random.default_rng(self.random_state)
        self._importances = np.zeros(self.n_features_in_)
        self._n_total = X.shape[0]

        self.root_ = self._build(X, y_enc, depth=0)

        total = self._importances.sum()
        self.feature_importances_ = self._importances / total if total > 0 else self._importances
        return self

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        counts = np.bincount(y, minlength=self.n_classes_)
        n = len(y)
        impurity = float(self._impurity_fn(counts))
        node = Node(value=counts / n, n_samples=n, impurity=impurity)

        # STOP CONDITIONS
        if (
            impurity == 0.0
            or n < self.min_samples_split
            or n < 2 * self.min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            return node

        split = self._best_split(X, y, impurity)
        if split is None:
            return node

        feature, threshold, child_impurity = split
        # Ważony spadek nieczystości => ważność cechy (MDI, jak w sklearn).
        self._importances[feature] += (n / self._n_total) * (impurity - child_impurity)

        mask = X[:, feature] <= threshold
        node.feature, node.threshold = feature, threshold
        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def _best_split(self, X: np.ndarray, y: np.ndarray, parent_impurity: float):
        """
        Zwraca (cecha, próg, ważona_nieczystość_dzieci) albo None.

        Losujemy kolejność cech i sprawdzamy je, dopóki nie obejrzymy
        k = max_features cech, które w tym węźle NIE są stałe (tak robi sklearn).
        """
        n = len(y)
        best = None
        best_impurity = parent_impurity
        visited = 0

        for j in self._rng.permutation(self.n_features_in_):
            if visited >= self._k_features:
                break
            col = X[:, j]
            if col.min() == col.max(): # Nihil novi? Nic nie da się podzielić.
                continue
            visited += 1

            # Sortujemy próbki po cesze j. Wtedy dla "podziału po i-tej próbce"
            # lewy liść to i+1 pierwszych próbek.
            order = np.argsort(col, kind="stable")
            xs, ys = col[order], y[order]

            onehot = np.eye(self.n_classes_)[ys] # (n, K)
            left_counts = np.cumsum(onehot, axis=0)[:-1] # (n-1, K) => wszystkie progi naraz.
            right_counts = left_counts[-1] + onehot[-1] - left_counts
            n_left = np.arange(1, n)
            n_right = n - n_left

            # Próg ma sens tylko między RÓŻNYMI wartościami cechy.
            valid = (xs[1:] > xs[:-1]) \
                & (n_left >= self.min_samples_leaf) \
                & (n_right >= self.min_samples_leaf)
            if not valid.any():
                continue

            weighted = (n_left * self._impurity_fn(left_counts)
                        + n_right * self._impurity_fn(right_counts)) / n
            weighted = np.where(valid, weighted, np.inf)
            i = int(np.argmin(weighted))

            if weighted[i] < best_impurity - 1e-12:
                best_impurity = float(weighted[i])
                threshold = (xs[i] + xs[i + 1]) / 2.0 # Środek między wartościami.
                best = (int(j), float(threshold), best_impurity)

        return best

    # HELPERS
    def _leaf_for(self, x: np.ndarray) -> Node:
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def _depth(self, node: Node) -> int:
        if node.is_leaf:
            return 0
        return 1 + max(self._depth(node.left), self._depth(node.right))

    def _n_leaves(self, node: Node) -> int:
        if node.is_leaf:
            return 1
        return self._n_leaves(node.left) + self._n_leaves(node.right)

    def _validate_params(self) -> None:
        if self.criterion not in CRITERIA:
            raise ValueError(f"criterion musi być jednym z {list(CRITERIA)}")
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("max_depth musi być >= 0 albo None")
        if self.min_samples_split < 2:
            raise ValueError("min_samples_split musi być >= 2")
        if self.min_samples_leaf < 1:
            raise ValueError("min_samples_leaf musi być >= 1")

    def _check_fitted(self) -> None:
        if self.root_ is None:
            raise RuntimeError("Model nie jest wytrenowany — najpierw wywołaj fit().")

    @staticmethod
    def _check_X_y(X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError("X musi być macierzą 2D (n_samples, n_features)")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError("y musi być wektorem 1D o długości n_samples")
        if len(y) == 0:
            raise ValueError("Pusty zbiór treningowy")
        if not np.all(np.isfinite(X)):
            raise ValueError("X zawiera NaN albo inf")
        return X, y

    def _check_X(self, X) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X musi mieć kształt (n, {self.n_features_in_})")
        return X
