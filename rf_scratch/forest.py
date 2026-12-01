"""
Las losowy (Random Forest) do klasyfikacji — implementacja od zera.

Dwa źródła losowości, które sprawiają, że drzewa się od siebie różnią:
    1. Bagging  — każde drzewo uczy się na próbce bootstrap
                  (losowanie n próbek ZE ZWRACANIEM z n dostępnych),
    2. Losowe cechy — w każdym węźle drzewo rozważa tylko max_features
                  losowych cech (domyślnie sqrt(liczba cech)).

Predykcja: uśredniamy predict_proba wszystkich drzew i bierzemy argmax
(soft voting — dokładnie tak robi scikit-learn).

OOB (out-of-bag): ok. 36.8% próbek nie trafia do danej próbki bootstrap
((1 - 1/n)^n -> 1/e). Można na nich ocenić drzewo bez osobnego zbioru walidacyjnego.

Dlaczego to działa: pojedyncze głębokie drzewo uczy się na pamięć
(duża wariancja — mała zmiana danych daje zupełnie inne drzewo).
Uśrednienie wielu RÓŻNYCH drzew znosi ich przypadkowe błędy, a wspólny
sygnał zostaje. Im mniej drzewa są ze sobą skorelowane, tym lepiej
działa uśrednianie — stąd oba źródła losowości.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .tree import DecisionTreeClassifier
from .metrics import accuracy_score


class RandomForestClassifier:
    """
    Parametry drzewa są przekazywane bez zmian
    do każdego DecisionTreeClassifier. Parametry specyficzne dla lasu:
        n_estimators : liczba drzew
        bootstrap    : czy każde drzewo dostaje próbkę bootstrap (False = całe dane)
        oob_score    : czy policzyć accuracy out-of-bag po treningu
        random_state : ziarno — z niego losowane są bootstrapy i ziarna drzew
    """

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
        self.estimators_: List[DecisionTreeClassifier] = []   # pusta lista = niewytrenowany

    # ------------------------------------------------------------------ API
    def fit(self, X, y) -> "RandomForestClassifier":
        self._validate_params()
        X, y = DecisionTreeClassifier._check_X_y(X, y)
        # Kodowanie etykiet robimy RAZ na poziomie lasu (a nie w każdym drzewie),
        # żeby wszystkie drzewa używały tej samej numeracji klas 0..K-1.
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        n = X.shape[0]

        # Jeden "główny" generator losowy dla całego lasu: to samo random_state
        # -> te same bootstrapy i te same ziarna drzew -> identyczny las.
        rng = np.random.default_rng(self.random_state)
        self.estimators_ = []
        self._bootstrap_indices = []   # zapamiętujemy, kto był w bootstrapie (potrzebne do OOB)

        for _ in range(self.n_estimators):
            # Bootstrap: n losowych indeksów z zakresu 0..n-1 ZE ZWRACANIEM.
            # Część próbek wystąpi kilka razy, a ok. 1/3 wcale (te są "out-of-bag").
            idx = rng.integers(0, n, size=n) if self.bootstrap else np.arange(n)
            tree = DecisionTreeClassifier(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(0, 2**31 - 1)),  # każde drzewo ma własne ziarno
            )
            # _fit zamiast fit: przekazujemy już zakodowane y oraz liczbę klas
            # CAŁEGO zbioru. Gdyby bootstrap nie zawierał np. klasy 2, zwykłe fit
            # uznałoby, że są tylko 2 klasy, i predict_proba miałoby złą liczbę kolumn.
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
        # Lista macierzy (n, K) — po jednej na drzewo — uśredniona po osi drzew.
        # To jest "soft voting": każde drzewo głosuje rozkładem prawdopodobieństw,
        # a nie samą etykietą.
        return np.mean([t.predict_proba(X) for t in self.estimators_], axis=0)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)          # tu sprawdzamy, czy model jest wytrenowany
        return self.classes_[np.argmax(proba, axis=1)]

    @property
    def feature_importances_(self) -> np.ndarray:
        # @property: liczone "w locie" przy każdym odczycie rf.feature_importances_.
        # Ważność w lesie = średnia ważności z poszczególnych drzew, znormalizowana do 1.
        self._check_fitted()
        imp = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        total = imp.sum()
        return imp / total if total > 0 else imp

    # ------------------------------------------------------------ pomocnicze
    def _compute_oob(self, X: np.ndarray, y_enc: np.ndarray) -> None:
        """
        Accuracy out-of-bag: każdą próbkę oceniamy tylko drzewami, które jej
        nie widziały w treningu. To uczciwa estymata błędu na nowych danych,
        bez odkładania osobnego zbioru walidacyjnego.
        """
        if not self.bootstrap:
            raise ValueError("oob_score=True wymaga bootstrap=True")
        n = X.shape[0]
        proba_sum = np.zeros((n, self.n_classes_))   # suma predict_proba od drzew "OOB" dla każdej próbki
        n_votes = np.zeros(n, dtype=int)             # ile drzew oceniło daną próbkę

        for tree, idx in zip(self.estimators_, self._bootstrap_indices):
            oob_mask = np.ones(n, dtype=bool)
            oob_mask[idx] = False          # próbki, których drzewo NIE widziało
            if oob_mask.any():
                proba_sum[oob_mask] += tree.predict_proba(X[oob_mask])
                n_votes[oob_mask] += 1

        # Przy małej liczbie drzew może się zdarzyć, że jakaś próbka była
        # w KAŻDYM bootstrapie — nie ma dla niej głosu OOB, więc ją pomijamy (NaN).
        has_vote = n_votes > 0
        self.oob_decision_function_ = np.full((n, self.n_classes_), np.nan)
        # n_votes[has_vote, None] dodaje oś, żeby podzielić każdy wiersz przez swoją liczbę głosów.
        self.oob_decision_function_[has_vote] = proba_sum[has_vote] / n_votes[has_vote, None]
        y_oob = np.argmax(self.oob_decision_function_[has_vote], axis=1)
        self.oob_score_ = accuracy_score(y_enc[has_vote], y_oob)

    def _validate_params(self) -> None:
        if not isinstance(self.n_estimators, (int, np.integer)) or self.n_estimators < 1:
            raise ValueError("n_estimators musi być dodatnią liczbą całkowitą")
        if self.oob_score and not self.bootstrap:
            # Bez bootstrapu każde drzewo widzi wszystkie próbki -> nie ma próbek OOB.
            raise ValueError("oob_score=True wymaga bootstrap=True")

    def _check_fitted(self) -> None:
        if not self.estimators_:
            raise RuntimeError("Model nie jest wytrenowany — najpierw wywołaj fit().")
