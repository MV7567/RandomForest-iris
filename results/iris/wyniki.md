# Porównanie: własny Random Forest vs scikit-learn — `iris`

Zbiór: 150 próbek, 4 cech, 3 klasy (setosa: 50, versicolor: 50, virginica: 50)  
Hiperparametry (oba modele): `{'n_estimators': 100, 'max_features': 'sqrt'}`

## 1. Podział 70/30 (stratyfikowany)

Zbiór testowy: 45 próbek.

| Model | Accuracy | Pomyłki |
|---|---|---|
| własny | 0.9333 | 3 |
| sklearn | 0.9111 | 4 |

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
| petal_length | 0.430 | 0.460 |
| petal_width | 0.416 | 0.424 |
| sepal_length | 0.129 | 0.091 |
| sepal_width | 0.025 | 0.025 |

Korelacja rang Spearmana między ważnościami ze wszystkich 4 cech: ρ = 1.000 (p = 0). ρ bliskie 1 oznacza, że oba modele układają cechy w tej samej kolejności.

![](feature_importances.png)

## 6. Czas (100 drzew, 105 próbek treningowych, 45 testowych, średnia z 5 uruchomień)

| Model | fit [ms] | predict [ms] |
|---|---|---|
| własny | 97.2 | 5.3 |
| sklearn | 102.1 | 5.8 |

Czasy uczenia są porównywalne (nasz / sklearn = 1.0×). Drzewa są małe, więc u sklearn dominuje stały narzut na każde drzewo, a nie samo liczenie.
