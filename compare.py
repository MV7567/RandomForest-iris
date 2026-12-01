"""
Porównanie własnej implementacji z scikit-learn na zbiorze Iris.

Uruchomienie:  python compare.py
Wyniki:        results/wyniki.md + wykresy PNG w results/

Eksperymenty:
  1. Pojedynczy podział 70/30 — accuracy + macierze pomyłek
  2. Powtarzana 5-krotna walidacja krzyżowa (10 powtórzeń = 50 wyników na model)
     + test statystyczny (scipy): czy różnica jest istotna?
  3. Accuracy w funkcji liczby drzew
  4. OOB score
  5. Ważność cech
  6. Czas uczenia i predykcji

Skrypt buduje raport jako listę linii Markdown (`report`), a na końcu
zapisuje ją do results/wyniki.md i wypisuje na ekran.
"""
import time
from pathlib import Path

import matplotlib
# Backend "Agg" rysuje do plików PNG bez otwierania okienek — skrypt działa
# też na serwerze bez ekranu. Musi być ustawiony PRZED importem pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier as SkRF   # alias, żeby nie kolidował z naszą klasą

from rf_scratch import (RandomForestClassifier, load_iris, train_test_split,
                        stratified_kfold, accuracy_score, confusion_matrix, FEATURE_NAMES)

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
PARAMS = dict(n_estimators=100, max_features="sqrt")   # te same hiperparametry dla obu


def make_models(seed):
    """Para świeżych (niewytrenowanych) modeli z identycznymi parametrami i ziarnem."""
    return {
        "własny": RandomForestClassifier(**PARAMS, random_state=seed),
        "sklearn": SkRF(**PARAMS, random_state=seed),
    }


def main():
    X, y = load_iris()
    classes = np.unique(y)
    report = ["# Porównanie: własny Random Forest vs scikit-learn (Iris)\n",
              f"Hiperparametry (oba modele): `{PARAMS}`\n"]

    # ---------------------------------------------------------- 1. hold-out
    # Jeden podział: 70% trening, 30% test. Szybki, ale wynik mocno zależy
    # od tego, które próbki trafiły do testu (45 próbek -> 1 błąd = 2.2 p.p.).
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    report.append("## 1. Podział 70/30 (stratyfikowany)\n")
    report.append("| Model | Accuracy |\n|---|---|")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))   # dwa wykresy obok siebie
    for ax, (name, model) in zip(axes, make_models(0).items()):
        y_pred = model.fit(X_tr, y_tr).predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        report.append(f"| {name} | {acc:.4f} |")
        cm = confusion_matrix(y_te, y_pred, labels=classes)
        # Rysujemy macierz pomyłek jako "mapę ciepła" i wpisujemy liczby w komórki
        # (biały tekst na ciemnym tle, czarny na jasnym).
        ax.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(3), classes, rotation=20)
        ax.set_yticks(range(3), classes)
        ax.set_xlabel("przewidziana"); ax.set_ylabel("prawdziwa")
        ax.set_title(f"{name} (acc = {acc:.3f})")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrices.png", dpi=120); plt.close(fig)
    report.append("\n![](confusion_matrices.png)\n")

    # ------------------------------------------------- 2. powtarzana CV + test
    # Żeby wynik nie zależał od jednego szczęśliwego podziału: 5-fold CV
    # powtórzona 10 razy z różnym tasowaniem = 50 wyników na model.
    # Oba modele są oceniane na TYCH SAMYCH foldach -> wyniki są sparowane.
    scores = {"własny": [], "sklearn": []}
    for rep in range(10):
        for train_idx, test_idx in stratified_kfold(y, n_splits=5, random_state=rep):
            for name, model in make_models(rep).items():
                model.fit(X[train_idx], y[train_idx])
                scores[name].append(accuracy_score(y[test_idx], model.predict(X[test_idx])))
    own, sk = np.array(scores["własny"]), np.array(scores["sklearn"])
    # Test t dla prób zależnych (sparowanych): H0 = średnia różnica między modelami wynosi 0.
    t_stat, t_p = stats.ttest_rel(own, sk)
    diff = own - sk
    # Wilcoxon = nieparametryczna wersja testu sparowanego (nie zakłada rozkładu
    # normalnego). Gdy wszystkie różnice są zerowe, scipy rzuca błąd, więc
    # ten przypadek obsługujemy ręcznie (p = 1: zero dowodów na różnicę).
    # zero_method="zsplit" — remisy (różnica 0, częste przy accuracy) dzielimy po równo.
    if np.allclose(diff, 0):
        w_p = 1.0
    else:
        w_p = stats.wilcoxon(own, sk, zero_method="zsplit").pvalue

    report.append("## 2. Walidacja krzyżowa 5-fold × 10 powtórzeń (50 wyników)\n")
    report.append("| Model | Średnia | Odch. std | Min | Max |\n|---|---|---|---|---|")
    for name, s in [("własny", own), ("sklearn", sk)]:
        # ddof=1 -> odchylenie standardowe z próby (dzielimy przez n-1).
        report.append(f"| {name} | {s.mean():.4f} | {s.std(ddof=1):.4f} | {s.min():.4f} | {s.max():.4f} |")
    report.append(
        f"\nTest t dla prób zależnych: t = {t_stat:.3f}, p = {t_p:.3f}  \n"
        f"Test Wilcoxona: p = {w_p:.3f}  \n"
        f"Wniosek: {'brak istotnej statystycznie różnicy' if min(t_p, w_p) > 0.05 else 'różnica istotna'} "
        f"(α = 0.05).\n")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([own, sk], tick_labels=["własny", "sklearn"])
    ax.set_ylabel("accuracy"); ax.set_title("Accuracy w CV (50 foldów)")
    fig.tight_layout(); fig.savefig(OUT / "cv_boxplot.png", dpi=120); plt.close(fig)
    report.append("![](cv_boxplot.png)\n")

    # ---------------------------------------------- 3. accuracy vs liczba drzew
    # Pokazuje efekt uśredniania: 1 drzewo jest niestabilne, a od kilkudziesięciu
    # drzew wynik się stabilizuje (więcej drzew nie powoduje przeuczenia).
    n_trees = [1, 2, 5, 10, 20, 50, 100, 200]
    curves = {"własny": [], "sklearn": []}
    for n in n_trees:
        acc_n = {"własny": [], "sklearn": []}
        for rep in range(5):
            for train_idx, test_idx in stratified_kfold(y, n_splits=5, random_state=rep):
                for name, cls in [("własny", RandomForestClassifier), ("sklearn", SkRF)]:
                    m = cls(n_estimators=n, max_features="sqrt", random_state=rep)
                    m.fit(X[train_idx], y[train_idx])
                    acc_n[name].append(accuracy_score(y[test_idx], m.predict(X[test_idx])))
        for name in curves:
            curves[name].append(np.mean(acc_n[name]))   # jedna średnia z 25 foldów na punkt wykresu
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, marker in [("własny", "o"), ("sklearn", "s")]:
        ax.plot(n_trees, curves[name], marker=marker, label=name)
    ax.set_xscale("log"); ax.set_xlabel("liczba drzew"); ax.set_ylabel("średnia accuracy (CV)")
    ax.legend(); ax.grid(alpha=0.3); ax.set_title("Accuracy vs liczba drzew")
    fig.tight_layout(); fig.savefig(OUT / "accuracy_vs_trees.png", dpi=120); plt.close(fig)
    report.append("## 3. Accuracy w funkcji liczby drzew\n")
    report.append("| Drzewa | " + " | ".join(map(str, n_trees)) + " |")
    report.append("|---|" + "---|" * len(n_trees))
    for name in curves:
        report.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in curves[name]) + " |")
    report.append("\n![](accuracy_vs_trees.png)\n")

    # ------------------------------------------------------------- 4. OOB
    # Uczymy na CAŁYM zbiorze — OOB samo w sobie jest estymatą błędu testowego,
    # więc nie potrzebujemy odkładać danych.
    own_oob = RandomForestClassifier(**PARAMS, oob_score=True, random_state=0).fit(X, y).oob_score_
    sk_oob = SkRF(**PARAMS, oob_score=True, random_state=0).fit(X, y).oob_score_
    report.append("## 4. OOB score (cały zbiór)\n")
    report.append(f"| Model | OOB |\n|---|---|\n| własny | {own_oob:.4f} |\n| sklearn | {sk_oob:.4f} |\n")

    # ----------------------------------------------------- 5. ważność cech
    own_imp = RandomForestClassifier(**PARAMS, random_state=0).fit(X, y).feature_importances_
    sk_imp = SkRF(**PARAMS, random_state=0).fit(X, y).feature_importances_
    fig, ax = plt.subplots(figsize=(7, 4))
    pos = np.arange(4)
    # Słupki obok siebie: przesunięcie o ±0.2 i szerokość 0.4.
    ax.bar(pos - 0.2, own_imp, 0.4, label="własny")
    ax.bar(pos + 0.2, sk_imp, 0.4, label="sklearn")
    ax.set_xticks(pos, FEATURE_NAMES); ax.set_ylabel("ważność (MDI)")
    ax.legend(); ax.set_title("Ważność cech")
    fig.tight_layout(); fig.savefig(OUT / "feature_importances.png", dpi=120); plt.close(fig)
    report.append("## 5. Ważność cech (Mean Decrease in Impurity)\n")
    report.append("| Cecha | własny | sklearn |\n|---|---|---|")
    for f, a, b in zip(FEATURE_NAMES, own_imp, sk_imp):
        report.append(f"| {f} | {a:.3f} | {b:.3f} |")
    report.append("\n![](feature_importances.png)\n")

    # ---------------------------------------------------------- 6. czas
    # time.perf_counter() = najdokładniejszy zegar do mierzenia krótkich odcinków.
    # Średnia z 5 uruchomień wygładza przypadkowe wahania.
    report.append("## 6. Czas (100 drzew, 105 próbek treningowych, średnia z 5 uruchomień)\n")
    report.append("| Model | fit [ms] | predict [ms] |\n|---|---|---|")
    for name, model in make_models(0).items():
        fit_t, pred_t = [], []
        for _ in range(5):
            t0 = time.perf_counter(); model.fit(X_tr, y_tr); fit_t.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); model.predict(X_te); pred_t.append(time.perf_counter() - t0)
        report.append(f"| {name} | {1000*np.mean(fit_t):.1f} | {1000*np.mean(pred_t):.1f} |")
    report.append(
        "\nNa Irisie (105 próbek) czasy są porównywalne: drzewa mają po kilkanaście węzłów, "
        "więc u sklearn dominuje stały narzut na każde drzewo (walidacja, tworzenie obiektów), "
        "a nie samo liczenie. Przy większych zbiorach sklearn wyraźnie wygrywa, bo budowę drzewa "
        "i predykcję ma w Cythonie, a my mamy pętlę po węzłach i przejście po drzewie w Pythonie.\n")

    (OUT / "wyniki.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


# Ten blok wykona się tylko przy "python compare.py", a nie przy imporcie pliku.
if __name__ == "__main__":
    main()
