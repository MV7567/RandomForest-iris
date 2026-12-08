# Random Forest od zera — Iris + Breast Cancer (30 cech)

Projekt zaliczeniowy (2 osoby). Własna implementacja lasu losowego w **NumPy**
(SciPy tylko do testów statystycznych w porównaniu), testy jednostkowe w **pytest**
i porównanie z `sklearn.ensemble.RandomForestClassifier`.

## Struktura

```
rf-iris/
├── data/
│   ├── iris.csv             # Iris: 150 próbek, 4 cechy, 3 klasy
│   └── breast_cancer.csv    # Breast Cancer Wisconsin: 569 próbek, 30 cech, 2 klasy
├── rf_scratch/              # IMPLEMENTACJA — tylko numpy
│   ├── tree.py              # drzewo decyzyjne CART (Gini / entropia)
│   ├── forest.py            # las losowy: bagging + losowe cechy + OOB
│   ├── metrics.py           # accuracy, macierz pomyłek, train_test_split, k-fold
│   └── data.py              # wczytywanie zbiorów z CSV (load_iris, load_breast_cancer, load_dataset)
├── tests/                   # testy jednostkowe (64 testy)
│   ├── test_tree.py
│   ├── test_forest.py
│   └── test_metrics.py
├── compare.py               # porównanie z scikit-learn -> results/<zbiór>/
└── results/
    ├── iris/                # raport wyniki.md + wykresy
    └── breast_cancer/
```

## Uruchomienie

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python -m pytest -v             # testy
python compare.py                          # porównanie na Irisie (~40 s)
python compare.py --dataset breast_cancer  # porównanie na 30 cechach (~2,5 min)
```

Przykład użycia:

```python
from rf_scratch import RandomForestClassifier, load_iris, train_test_split, accuracy_score

X, y = load_iris()
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
rf = RandomForestClassifier(n_estimators=100, oob_score=True, random_state=0).fit(X_tr, y_tr)
print(accuracy_score(y_te, rf.predict(X_te)), rf.oob_score_)
```

## Jak działa algorytm (w skrócie)

**Drzewo decyzyjne (CART).** W każdym węźle, dla każdej rozważanej cechy, sortujemy
próbki po tej cesze i sprawdzamy wszystkie progi leżące między kolejnymi różnymi
wartościami. Liczności klas po lewej stronie liczymy jednym `cumsum`, więc wszystkie progi
danej cechy oceniamy naraz, bez pętli. Wybieramy podział o najmniejszej ważonej
nieczystości dzieci:

- Gini: `G = 1 − Σ pₖ²`
- Entropia: `H = −Σ pₖ log₂ pₖ`

Rekurencja kończy się, gdy węzeł jest czysty, osiągnięto `max_depth`, jest za mało próbek
(`min_samples_split`, `min_samples_leaf`) albo żaden podział nie zmniejsza nieczystości.
Liść przechowuje **rozkład klas**, nie samą etykietę.

**Las losowy.** Każde z `n_estimators` drzew:
1. dostaje próbkę **bootstrap**, czyli n losowań ze zwracaniem z n próbek,
2. w **każdym węźle** rozważa tylko `max_features` losowych cech (domyślnie √4 = 2).

To dekoreluje drzewa: pojedyncze drzewo ma duży rozrzut (wariancję), a uśrednienie wielu
słabo skorelowanych drzew ten rozrzut zmniejsza. Predykcja to średnia `predict_proba`
wszystkich drzew i `argmax` (soft voting, tak samo jak w sklearn).

**OOB (out-of-bag).** Szansa, że próbka nie trafi do bootstrapu, to (1−1/n)ⁿ ≈ 1/e ≈ 36,8%.
Każdą próbkę oceniamy tylko drzewami, które jej nie widziały, i dostajemy estymatę
accuracy bez osobnego zbioru walidacyjnego.

**Ważność cech (MDI).** Suma ważonych spadków nieczystości `(Nₜ/N)·ΔI` po wszystkich
węzłach, które dzielą po danej cesze, znormalizowana do 1 i uśredniona po drzewach.

## Podział pracy (propozycja)

| | Osoba A — „drzewo” | Osoba B — „las + eksperymenty” |
|---|---|---|
| Kod | `tree.py` (Gini/entropia, szukanie podziału, rekurencja, MDI) | `forest.py` (bootstrap, losowe cechy, soft voting, OOB), `metrics.py`, `data.py` |
| Testy | `test_tree.py` | `test_forest.py`, `test_metrics.py` |
| Porównanie | sekcje 1 i 5 raportu (macierze pomyłek, ważność cech) | `compare.py`: CV + testy statystyczne, krzywa vs liczba drzew, OOB, czasy |
| Na prezentacji | jak drzewo wybiera podział, warunki stopu | dlaczego las > drzewo, bagging, OOB, wnioski z porównania |

Sugerowany workflow w Git: osobne branche `feature/tree` i `feature/forest`. Interfejs między
częściami to jedna metoda: `DecisionTreeClassifier._fit(X, y_enc, n_classes)`, więc osoba B
może pisać las równolegle, zanim drzewo jest gotowe.

## Wyniki: Iris (szczegóły w `results/iris/wyniki.md`)

| | własny | sklearn |
|---|---|---|
| Accuracy, podział 70/30 | 0.933 | 0.911 |
| Accuracy, CV 5×10 (średnia ± std) | 0.955 ± 0.034 | 0.951 ± 0.033 |
| OOB score | 0.953 | 0.953 |

Test t dla prób zależnych i test Wilcoxona dają p ≈ 0.11, więc **brak istotnej
statystycznie różnicy** między implementacjami. Drobne różnice w liczbach biorą się z innego
generatora losowego (inne próbki bootstrap i inne wylosowane cechy), a nie z innego algorytmu.

## Wyniki: Breast Cancer Wisconsin, 30 cech (szczegóły w `results/breast_cancer/wyniki.md`)

Zbiór: 569 próbek (212 złośliwych, 357 łagodnych), 30 cech opisujących jądra komórkowe
z obrazów biopsji (promień, tekstura, obwód, pole, wklęsłość itd.; każda w trzech wersjach:
średnia `mean_`, błąd standardowy `_error` i najgorsza wartość `worst_`).

| | własny | sklearn |
|---|---|---|
| Accuracy, podział 70/30 | 0.942 | 0.936 |
| Accuracy, CV 5×10 (średnia ± std) | 0.961 ± 0.016 | 0.960 ± 0.015 |
| OOB score | 0.965 | 0.970 |
| Czas fit, 100 drzew | ~650 ms | ~145 ms |

Test t (p = 0.23) i Wilcoxona (p = 0.31): **brak istotnej różnicy w jakości**. Rankingi ważności
cech są zgodne (korelacja Spearmana ρ = 0.91), a w obu modelach dominują cechy „worst_”
(obwód, promień, wklęsłe punkty). Na tym zbiorze widać za to różnicę w szybkości: sklearn uczy
się ok. 4,5× szybciej, bo budowa drzewa jest u niego skompilowana (Cython). Na Irisie tej
różnicy nie było, bo drzewa były zbyt małe.

## Możliwe pytania prowadzącego

- *Czemu nie daje się dokładnie tych samych wyników co sklearn?* Inny RNG, więc inne bootstrapy
  i inne losowane cechy. Przy `bootstrap=False, max_features=None` las sprowadza się do jednego
  drzewa (jest na to test).
- *Czemu próg to środek między wartościami?* Dowolny próg w tym przedziale daje na danych
  treningowych ten sam podział, a środek najlepiej generalizuje na nowe próbki.
- *Co jeśli bootstrap nie zawiera którejś klasy?* Drzewo dostaje `n_classes` z lasu, więc
  `predict_proba` zawsze ma 3 kolumny w tej samej kolejności (jest na to test).
- *Dlaczego `max_features = sqrt`?* To standardowa heurystyka dla klasyfikacji: kompromis między
  siłą pojedynczego drzewa a korelacją między drzewami.
