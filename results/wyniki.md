# Porównanie: własny Random Forest vs scikit-learn (Iris)

Hiperparametry (oba modele): `{'n_estimators': 100, 'max_features': 'sqrt'}`

## 1. Podział 70/30 (stratyfikowany)

| Model | Accuracy |
|---|---|
| własny | 0.9333 |
| sklearn | 0.9111 |

![](confusion_matrices.png)

## 2. Walidacja krzyżowa 5-fold × 10 powtórzeń (50 wyników)

| Model | Średnia | Odch. std | Min | Max |
|---|---|---|---|---|
| własny | 0.9547 | 0.0335 | 0.9000 | 1.0000 |
| sklearn | 0.9507 | 0.0325 | 0.9000 | 1.0000 |

Test t dla prób zależnych: t = 1.630, p = 0.110  
Test Wilcoxona: p = 0.116  
Wniosek: brak istotnej statystycznie różnicy (α = 0.05).

![](cv_boxplot.png)

## 3. Accuracy w funkcji liczby drzew

| Drzewa | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|
| własny | 0.933 | 0.941 | 0.947 | 0.953 | 0.953 | 0.957 | 0.953 | 0.953 |
| sklearn | 0.932 | 0.936 | 0.947 | 0.948 | 0.947 | 0.949 | 0.952 | 0.951 |

![](accuracy_vs_trees.png)

## 4. OOB score (cały zbiór)

| Model | OOB |
|---|---|
| własny | 0.9533 |
| sklearn | 0.9533 |

## 5. Ważność cech (Mean Decrease in Impurity)

| Cecha | własny | sklearn |
|---|---|---|
| sepal_length | 0.129 | 0.091 |
| sepal_width | 0.025 | 0.025 |
| petal_length | 0.430 | 0.460 |
| petal_width | 0.416 | 0.424 |

![](feature_importances.png)

## 6. Czas (100 drzew, 105 próbek treningowych, średnia z 5 uruchomień)

| Model | fit [ms] | predict [ms] |
|---|---|---|
| własny | 265.3 | 9.1 |
| sklearn | 234.4 | 15.6 |

Na Irisie (105 próbek) czasy są porównywalne: drzewa mają po kilkanaście węzłów, więc u sklearn dominuje stały narzut na każde drzewo (walidacja, tworzenie obiektów), a nie samo liczenie. Przy większych zbiorach sklearn wyraźnie wygrywa, bo budowę drzewa i predykcję ma w Cythonie, a my mamy pętlę po węzłach i przejście po drzewie w Pythonie.
