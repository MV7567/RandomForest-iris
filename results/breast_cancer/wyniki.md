# Porównanie: własny Random Forest vs scikit-learn — `breast_cancer`

Zbiór: 569 próbek, 30 cech, 2 klasy (benign: 357, malignant: 212)  
Hiperparametry (oba modele): `{'n_estimators': 100, 'max_features': 'sqrt'}`

## 1. Podział 70/30 (stratyfikowany)

Zbiór testowy: 171 próbek.

| Model | Accuracy | Pomyłki |
|---|---|---|
| własny | 0.9415 | 10 |
| sklearn | 0.9357 | 11 |

![](confusion_matrices.png)

## 2. Walidacja krzyżowa 5-fold × 10 powtórzeń (50 wyników)

| Model | Średnia | Odch. std | Min | Max |
|---|---|---|---|---|
| własny | 0.9611 | 0.0164 | 0.9204 | 0.9913 |
| sklearn | 0.9599 | 0.0153 | 0.9292 | 0.9826 |

Test t dla prób zależnych: t = 1.230, p = 0.225  
Test Wilcoxona: p = 0.311  
Wniosek: brak istotnej statystycznie różnicy (α = 0.05).

![](cv_boxplot.png)

## 3. Accuracy w funkcji liczby drzew

| Drzewa | 1 | 2 | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|
| własny | 0.925 | 0.933 | 0.953 | 0.956 | 0.960 | 0.960 | 0.961 | 0.960 |
| sklearn | 0.925 | 0.935 | 0.954 | 0.957 | 0.956 | 0.960 | 0.961 | 0.960 |

![](accuracy_vs_trees.png)

## 4. OOB score (cały zbiór)

| Model | OOB |
|---|---|
| własny | 0.9649 |
| sklearn | 0.9701 |

## 5. Ważność cech (Mean Decrease in Impurity)

Pokazane 10 najważniejszych cech z 30. Te cechy mają łącznie 80% ważności u nas i 81% w sklearn.

| Cecha | własny | sklearn |
|---|---|---|
| worst_perimeter | 0.139 | 0.174 |
| worst_concave_points | 0.152 | 0.119 |
| worst_radius | 0.119 | 0.122 |
| mean_concave_points | 0.118 | 0.089 |
| worst_area | 0.078 | 0.075 |
| mean_concavity | 0.048 | 0.072 |
| mean_area | 0.041 | 0.045 |
| mean_perimeter | 0.024 | 0.054 |
| mean_radius | 0.049 | 0.024 |
| area_error | 0.033 | 0.039 |

Korelacja rang Spearmana między ważnościami ze wszystkich 30 cech: ρ = 0.911 (p = 2.6e-12). ρ bliskie 1 oznacza, że oba modele układają cechy w tej samej kolejności.

![](feature_importances.png)

## 6. Czas (100 drzew, 398 próbek treningowych, 171 testowych, średnia z 5 uruchomień)

| Model | fit [ms] | predict [ms] |
|---|---|---|
| własny | 1266.4 | 36.0 |
| sklearn | 322.3 | 13.1 |

sklearn uczy się 3.9× szybciej. Budowę drzewa ma w Cythonie (kod kompilowany), a u nas pętla po węzłach i rekurencja są w Pythonie. Im większe drzewa (więcej próbek i cech), tym bardziej ta różnica rośnie.
