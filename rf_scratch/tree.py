"""
Drzewo decyzyjne do klasyfikacji (algorytm CART)

Idea w jednym zdaniu: rekurencyjnie dzielimy zbiór na dwie części pytaniem
czy cecha j <= próg?, za każdym razem wybierając takie pytanie, po którym
grupy są jak najbardziej czyste (zawierają głównie jedną klasę).

Przykład dla Iris (typowy korzeń drzewa):
                    petal_length <= 2.45 ?
                   /                      \\
              TAK /                        \\ NIE
          [setosa 100%]             petal_width <= 1.75 ?
                                     /                \\
                           [versicolor ~90%]   [virginica ~98%]

Predykcja nowej próbki = zejście od korzenia do liścia, odpowiadając
na kolejne pytania; liść zwraca rozkład klas, które do niego trafiły.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


# --------------------------------------------------------------------------
# Miary nieczystości. Przyjmują liczności klas o kształcie (..., n_classes),
# więc działają zarówno dla jednego węzła, jak i dla wielu progów naraz.
#
# Nieczystość mówi, jak bardzo wymieszane są klasy w węźle:
#   0     -> wszystkie próbki z jednej klasy (węzeł czysty, idealnie),
#   duża  -> klasy wymieszane po równo (najgorzej).
# Przykład: counts = [10, 0, 0] -> 0;  counts = [5, 5] -> Gini 0.5, entropia 1.0.
# --------------------------------------------------------------------------
def gini(counts: np.ndarray) -> np.ndarray:
    """Gini = 1 - sum(p_k^2)."""
    counts = np.asarray(counts, dtype=float)
    # Liczności -> proporcje p_k. keepdims=True, żeby dzielenie działało
    # wierszami także dla macierzy (wiele węzłów/progów naraz).
    total = counts.sum(axis=-1, keepdims=True)
    # np.maximum(total, 1) chroni przed dzieleniem przez 0 dla pustego węzła.
    p = counts / np.maximum(total, 1.0)
    # Gini = prawdopodobieństwo, że dwie losowo wybrane próbki mają RÓŻNE klasy.
    return 1.0 - np.sum(p * p, axis=-1)


def entropy(counts: np.ndarray) -> np.ndarray:
    """Entropia = -sum(p_k * log2 p_k), z konwencją 0 * log 0 = 0."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    p = counts / np.maximum(total, 1.0)
    # log2(0) = -inf, a 0 * -inf = nan. Wyciszamy ostrzeżenia NumPy
    # i ręcznie wstawiamy 0 tam, gdzie p == 0 (granica p*log p -> 0).
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(p > 0, np.log2(p), 0.0)
    # Entropia w bitach: ile średnio informacji brakuje, żeby poznać klasę.
    return -np.sum(p * logp, axis=-1)


# Słownik pozwala wybrać funkcję po nazwie: CRITERIA["gini"] -> funkcja gini.
CRITERIA = {"gini": gini, "entropy": entropy}


def resolve_max_features(max_features, n_features: int) -> int:
    """Zamienia parametr max_features na konkretną liczbę cech."""
    # Akceptujemy te same formy co scikit-learn:
    #   None   -> wszystkie cechy (zwykłe drzewo),
    #   "sqrt" -> sqrt(4) = 2 dla Iris (domyślne w lesie),
    #   "log2" -> log2(4) = 2,
    #   int    -> dokładnie tyle cech,
    #   float  -> ułamek liczby cech, np. 0.5 -> 2.
    if max_features is None:
        k = n_features
    elif max_features == "sqrt":
        k = int(np.sqrt(n_features))
    elif max_features == "log2":
        k = int(np.log2(n_features))
    # bool to w Pythonie podklasa int (True == 1), więc wykluczamy go jawnie,
    # żeby max_features=True nie zostało po cichu potraktowane jako 1.
    elif isinstance(max_features, (int, np.integer)) and not isinstance(max_features, bool):
        k = int(max_features)
    elif isinstance(max_features, float):
        if not 0.0 < max_features <= 1.0:
            raise ValueError("max_features jako float musi być w przedziale (0, 1].")
        k = int(max_features * n_features)
    else:
        raise ValueError(f"Nieznana wartość max_features: {max_features!r}")
    if k < 1 or k > n_features:
        # sqrt/log2 dla małej liczby cech może dać 0 -> bierzemy przynajmniej 1
        # (a za duże int przycinamy do liczby dostępnych cech).
        k = min(max(k, 1), n_features)
    return k


@dataclass
class Node:
    """
    Węzeł drzewa. Liść ma feature == None.

    Węzeł wewnętrzny zadaje pytanie "x[feature] <= threshold?" i ma dwoje
    dzieci. Liść nie zadaje pytania — tylko zwraca `value`.
    @dataclass automatycznie generuje __init__ z poniższych pól.
    """
    value: np.ndarray                 # rozkład klas w węźle (prawdopodobieństwa)
    n_samples: int                    # ile próbek treningowych trafiło do węzła
    impurity: float                   # nieczystość (Gini/entropia) tych próbek
    feature: Optional[int] = None     # indeks cechy, po której dzielimy
    threshold: Optional[float] = None # próg podziału
    left: Optional["Node"] = None     # próbki z x[feature] <= threshold
    right: Optional["Node"] = None    # próbki z x[feature] >  threshold

    @property
    def is_leaf(self) -> bool:
        return self.feature is None


class DecisionTreeClassifier:
    """
    Parametry (nazwy jak w scikit-learn, żeby łatwo porównywać):
        criterion         : "gini" | "entropy"
        max_depth         : maksymalna głębokość (None = bez limitu)
        min_samples_split : minimalna liczba próbek, żeby w ogóle próbować dzielić węzeł
        min_samples_leaf  : minimalna liczba próbek w każdym dziecku
        max_features      : ile losowych cech rozważać w KAŻDYM węźle
                            (None = wszystkie; w lesie zwykle "sqrt")
        random_state      : ziarno losowania cech

    Konwencja jak w sklearn: atrybuty z podkreśleniem na końcu (root_,
    classes_, feature_importances_) powstają dopiero w fit(), czyli są
    "wyuczone", a nie podane przez użytkownika.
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
        # Konstruktor TYLKO zapamiętuje parametry — nic nie liczy.
        # Walidacja odbywa się w fit() (tak samo jak w sklearn).
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.root_: Optional[Node] = None   # None = model jeszcze nie wytrenowany

    # ------------------------------------------------------------------ API
    def fit(self, X, y) -> "DecisionTreeClassifier":
        X, y = self._check_X_y(X, y)
        # Etykiety mogą być dowolne (np. stringi) -> kodujemy na 0..K-1
        # np.unique zwraca posortowane unikalne klasy oraz (return_inverse)
        # dla każdej próbki numer jej klasy, np. ["b","a","b"] -> classes_=["a","b"], y_enc=[1,0,1].
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        return self._fit(X, y_enc, len(self.classes_))

    def predict_proba(self, X) -> np.ndarray:
        # Dla każdej próbki schodzimy do liścia i zwracamy jego rozkład klas.
        # Wynik: macierz (n_próbek, n_klas), każdy wiersz sumuje się do 1.
        X = self._check_X(X)
        return np.array([self._leaf_for(x).value for x in X])

    def predict(self, X) -> np.ndarray:
        # Klasa = ta z największym prawdopodobieństwem w liściu.
        # argmax daje numer 0..K-1, a classes_ zamienia go z powrotem na etykietę.
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_depth(self) -> int:
        self._check_fitted()
        return self._depth(self.root_)

    def get_n_leaves(self) -> int:
        self._check_fitted()
        return self._n_leaves(self.root_)

    # --------------------------------------------------- budowa drzewa
    def _fit(self, X: np.ndarray, y_enc: np.ndarray, n_classes: int) -> "DecisionTreeClassifier":
        """
        Wersja fit dla już zakodowanych etykiet. Używa jej las: próbka bootstrap
        może nie zawierać którejś klasy, a my chcemy, żeby każde drzewo zwracało
        prawdopodobieństwa dla WSZYSTKICH klas w tej samej kolejności.
        """
        self._validate_params()
        # Gdy _fit wołany jest bezpośrednio przez las, classes_ jeszcze nie istnieje —
        # wtedy klasami są po prostu liczby 0..K-1 (las sam tłumaczy je na etykiety).
        if not hasattr(self, "classes_") or len(self.classes_) != n_classes:
            self.classes_ = np.arange(n_classes)
        self.n_classes_ = n_classes
        self.n_features_in_ = X.shape[1]
        self._k_features = resolve_max_features(self.max_features, self.n_features_in_)
        self._impurity_fn = CRITERIA[self.criterion]
        # Własny generator losowy drzewa: to samo ziarno -> identyczne drzewo.
        self._rng = np.random.default_rng(self.random_state)
        # Tu będziemy sumować "zasługi" każdej cechy (patrz _build).
        self._importances = np.zeros(self.n_features_in_)
        self._n_total = X.shape[0]

        # Cała praca dzieje się tutaj: rekurencyjna budowa od korzenia.
        self.root_ = self._build(X, y_enc, depth=0)

        # Normalizujemy ważności, żeby sumowały się do 1. Jeśli drzewo to sam
        # liść (żadnego podziału), wszystkie są 0 i zostawiamy je bez dzielenia.
        total = self._importances.sum()
        self.feature_importances_ = self._importances / total if total > 0 else self._importances
        return self

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        """
        Buduje (pod)drzewo dla próbek X, y i zwraca jego korzeń.

        Schemat rekurencji:
          1. policz rozkład klas w węźle,
          2. jeśli spełniony warunek stopu -> zwróć liść,
          3. znajdź najlepszy podział,
          4. podziel próbki na lewe/prawe i zbuduj dzieci tą samą funkcją.
        """
        # bincount liczy, ile próbek ma każdą klasę; minlength gwarantuje
        # wektor długości n_classes nawet, gdy jakiejś klasy tu nie ma.
        counts = np.bincount(y, minlength=self.n_classes_)
        n = len(y)
        impurity = float(self._impurity_fn(counts))
        # Każdy węzeł (nie tylko liść) zapamiętuje rozkład klas — dzięki temu,
        # gdy za chwilę okaże się liściem, ma już gotową odpowiedź.
        node = Node(value=counts / n, n_samples=n, impurity=impurity)

        # Warunki stopu
        if (
            impurity == 0.0                                   # węzeł czysty — nie ma czego poprawiać
            or n < self.min_samples_split                     # za mało próbek, by dzielić
            or n < 2 * self.min_samples_leaf                  # nie da się dać obu dzieciom po min_samples_leaf
            or (self.max_depth is not None and depth >= self.max_depth)  # osiągnięto limit głębokości
        ):
            return node

        split = self._best_split(X, y, impurity)
        if split is None:
            # Żaden podział nie zmniejsza nieczystości -> zostajemy liściem.
            return node

        feature, threshold, child_impurity = split
        # Ważony spadek nieczystości -> ważność cechy (MDI, jak w sklearn)
        # Waga n/N: podział w korzeniu (wszystkie próbki) liczy się bardziej
        # niż podział głęboko w drzewie, który dotyczy kilku próbek.
        self._importances[feature] += (n / self._n_total) * (impurity - child_impurity)

        # mask[i] = True -> próbka i idzie w lewo. ~mask to negacja (w prawo).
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

        "Ważona nieczystość dzieci" = (n_L * I(L) + n_R * I(R)) / n.
        Szukamy podziału, który ją MINIMALIZUJE; musi być mniejsza niż
        nieczystość rodzica, inaczej podział nic nie daje.
        """
        n = len(y)
        best = None
        best_impurity = parent_impurity   # podział musi pobić samego rodzica
        visited = 0

        # Losowa permutacja cech — to jest "losowość cech" lasu losowego.
        # Przy max_features=None sprawdzamy i tak wszystkie, więc kolejność
        # nie ma wpływu na wynik (poza remisami).
        for j in self._rng.permutation(self.n_features_in_):
            if visited >= self._k_features:
                break
            col = X[:, j]
            if col.min() == col.max():      # stała cecha -> nic nie da się podzielić
                continue
            visited += 1

            # Sortujemy próbki po cesze j. Wtedy "podział po i-tej próbce"
            # = lewe dziecko to i+1 pierwszych próbek.
            order = np.argsort(col, kind="stable")
            xs, ys = col[order], y[order]

            # Sztuczka wektoryzacyjna — zamiast pętli po progach:
            # onehot[i] = wektor [0,..,1,..,0] z jedynką na pozycji klasy próbki i.
            # cumsum po wierszach -> left_counts[i] = liczności klas w i+1
            # pierwszych próbkach, czyli w lewym dziecku dla i-tego progu.
            # Przykład: ys=[0,0,1] -> onehot=[[1,0],[1,0],[0,1]]
            #           cumsum=[[1,0],[2,0],[2,1]] -> left_counts=[[1,0],[2,0]]
            onehot = np.eye(self.n_classes_)[ys]          # (n, K)
            left_counts = np.cumsum(onehot, axis=0)[:-1]  # (n-1, K) — wszystkie progi naraz
            # Prawe dziecko = wszystko minus lewe. left_counts[-1] + onehot[-1]
            # to suma wszystkich próbek (ostatni wiersz pełnego cumsum).
            right_counts = left_counts[-1] + onehot[-1] - left_counts
            n_left = np.arange(1, n)       # rozmiary lewego dziecka: 1, 2, ..., n-1
            n_right = n - n_left

            # Próg ma sens tylko między RÓŻNYMI wartościami cechy
            # (między dwiema równymi wartościami nie da się postawić granicy)
            # i tylko taki, który zostawia w obu dzieciach >= min_samples_leaf próbek.
            valid = (xs[1:] > xs[:-1]) \
                & (n_left >= self.min_samples_leaf) \
                & (n_right >= self.min_samples_leaf)
            if not valid.any():
                continue

            # Nieczystość liczona dla WSZYSTKICH progów jednym wywołaniem
            # (dlatego gini/entropy przyjmują macierze).
            weighted = (n_left * self._impurity_fn(left_counts)
                        + n_right * self._impurity_fn(right_counts)) / n
            weighted = np.where(valid, weighted, np.inf)   # niedozwolone progi "wykluczamy"
            i = int(np.argmin(weighted))

            # Tolerancja 1e-12 chroni przed błędami zaokrągleń float: podział
            # musi realnie (a nie o 0.0000000001) poprawić wynik.
            if weighted[i] < best_impurity - 1e-12:
                best_impurity = float(weighted[i])
                threshold = (xs[i] + xs[i + 1]) / 2.0   # środek między wartościami
                best = (int(j), float(threshold), best_impurity)

        return best

    # ------------------------------------------------------------ pomocnicze
    def _leaf_for(self, x: np.ndarray) -> Node:
        # Zejście od korzenia do liścia dla JEDNEJ próbki x:
        # w każdym węźle odpowiadamy na pytanie x[feature] <= threshold.
        node = self.root_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def _depth(self, node: Node) -> int:
        # Głębokość = najdłuższa ścieżka od węzła do liścia (liść ma 0).
        if node.is_leaf:
            return 0
        return 1 + max(self._depth(node.left), self._depth(node.right))

    def _n_leaves(self, node: Node) -> int:
        if node.is_leaf:
            return 1
        return self._n_leaves(node.left) + self._n_leaves(node.right)

    def _validate_params(self) -> None:
        # Sprawdzenie parametrów z konstruktora — błąd od razu, z czytelnym komunikatem,
        # zamiast dziwnego zachowania gdzieś głęboko w rekurencji.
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
        # Walidacja danych treningowych. @staticmethod, bo nie potrzebuje self —
        # dzięki temu las może jej użyć: DecisionTreeClassifier._check_X_y(X, y).
        # np.asarray pozwala podawać zwykłe listy Pythona zamiast tablic NumPy.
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
        # Walidacja danych do predykcji: model musi być wytrenowany,
        # a X musi mieć tyle samo cech co dane treningowe.
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X musi mieć kształt (n, {self.n_features_in_})")
        return X
