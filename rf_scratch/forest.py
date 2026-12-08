"""
Klasyfikacja lasem losowym (Random Forest). Implementacja
from scratch.

Aby odróżnić od siebie drzew, wprowadzamy następujące źródła losowości:
1. Bagging: każde drzewo uczy się na próbce bootstrap (losowanie n próbek ZE ZWRACANIEM z n dostępnych).
2. Losowe cechy: w każdym węźle algorytm rozważa tylko max_features losowych cech (domyślnie sqrt(liczba cech)).

Predykcja: uśredniamy predict_proba wszystkich drzew i bierzemy wartość najdokładniejszą (argmax). 
(SOFT VOTING: dokładnie tak samo robi scikit-learn).

OOB (out-of-bag): ok. 36.8% próbek nie trafia do danej próbki bootstrap,
((1 - 1/n)^n -> 1/e) więc można na nich ocenić drzewo "za darmo", bez osobnego zbioru walidacyjnego.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .tree import DecisionTreeClassifier
from .metrics import accuracy_score


class RandomForestClassifier:
    def __init__(
        self,
        n_estimators: int = 100,
        criterion: str = "gini",
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features="sqrt",
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: Optional[int] = None,
    ):
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state
        self.estimators_: List[DecisionTreeClassifier] = []

    # API
    def fit(self, X, y) -> "RandomForestClassifier":
        self._validate_params()
        X, y = DecisionTreeClassifier._check_X_y(X, y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        n = X.shape[0]

        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        self._bootstrap_indices = []

        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n) if self.bootstrap else np.arange(n)
            tree = DecisionTreeClassifier(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(0, 2**31 - 1)),  # każde drzewo ma własne ziarno
            )
            tree._fit(X[idx], y_enc[idx], self.n_classes_)
            self.estimators_.append(tree)
            self._bootstrap_indices.append(idx)

        if self.oob_score:
            self._compute_oob(X, y_enc)
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X musi mieć kształt (n, {self.n_features_in_})")
        return np.mean([t.predict_proba(X) for t in self.estimators_], axis=0)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)          # tu sprawdzamy, czy model jest wytrenowany
        return self.classes_[np.argmax(proba, axis=1)]

    @property
    def feature_importances_(self) -> np.ndarray:
        self._check_fitted()
        imp = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        total = imp.sum()
        return imp / total if total > 0 else imp

    # HELPERS
    def _compute_oob(self, X: np.ndarray, y_enc: np.ndarray) -> None:
        if not self.bootstrap:
            raise ValueError("oob_score=True wymaga bootstrap=True")
        n = X.shape[0]
        proba_sum = np.zeros((n, self.n_classes_))
        n_votes = np.zeros(n, dtype=int)

        for tree, idx in zip(self.estimators_, self._bootstrap_indices):
            oob_mask = np.ones(n, dtype=bool)
            oob_mask[idx] = False          # próbki, których drzewo NIE widziało
            if oob_mask.any():
                proba_sum[oob_mask] += tree.predict_proba(X[oob_mask])
                n_votes[oob_mask] += 1

        has_vote = n_votes > 0
        self.oob_decision_function_ = np.full((n, self.n_classes_), np.nan)
        self.oob_decision_function_[has_vote] = proba_sum[has_vote] / n_votes[has_vote, None]
        y_oob = np.argmax(self.oob_decision_function_[has_vote], axis=1)
        self.oob_score_ = accuracy_score(y_enc[has_vote], y_oob)

    def _validate_params(self) -> None:
        if not isinstance(self.n_estimators, (int, np.integer)) or self.n_estimators < 1:
            raise ValueError("n_estimators musi być dodatnią liczbą całkowitą")
        if self.oob_score and not self.bootstrap:
            raise ValueError("oob_score=True wymaga bootstrap=True")

    def _check_fitted(self) -> None:
        if not self.estimators_:
            raise RuntimeError("Model nie jest wytrenowany — najpierw wywołaj fit().")
