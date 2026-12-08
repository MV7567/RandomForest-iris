"""
TEST => Porównanie US VS SKLEARN.

Uruchomienie:
1. python compare.py # Iris (domyślnie)
2. python compare.py --dataset breast_cancer  # 30 cech, 569 próbek <= scikit zawiera już te zbiór. 

Wyniki:  results/<zbiór>/wyniki.md i wykresy PNG.

Eksperymenty:
  1. Pojedynczy podział 70/30: accuracy + macierze pomyłek.
  2. Powtarzana 5-krotna walidacja krzyżowa (10 powtórzeń = 50 wyników na model)
     i test statystyczny (scipy): czy różnica jest istotna?
  3. Accuracy w funkcji liczby drzew.
  4. OOB score.
  5. Ważność cech i zgodność rankingów (korelacja Spearmana).
  6. Czas uczenia i predykcji.
"""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier as SkRF

from rf_scratch import (RandomForestClassifier, load_dataset, train_test_split,
                        stratified_kfold, accuracy_score, confusion_matrix)
from rf_scratch.data import DATASETS

PARAMS = dict(n_estimators=100, max_features="sqrt") # Te same hiperparametry dla obu.
TOP_K = 10 # Tyle cech chcemy pokazać, gdy jest ich dużo.


def make_models(seed):
    return {
        "własny": RandomForestClassifier(**PARAMS, random_state=seed),
        "sklearn": SkRF(**PARAMS, random_state=seed),
    }


def main(dataset: str):
    X, y, feature_names = load_dataset(dataset)
    classes = np.unique(y)
    n, d = X.shape
    out = Path(__file__).parent / "results" / dataset
    out.mkdir(parents=True, exist_ok=True)

    report = [f"# Porównanie: własny Random Forest vs scikit-learn — `{dataset}`\n",
              f"Zbiór: {n} próbek, {d} cech, {len(classes)} klasy "
              f"({', '.join(f'{c}: {np.sum(y == c)}' for c in classes)})  ",
              f"Hiperparametry (oba modele): `{PARAMS}`\n"]

    # 1. HOLD-OUT
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    report.append("## 1. Podział 70/30 (stratyfikowany)\n")
    report.append(f"Zbiór testowy: {len(y_te)} próbek.\n")
    report.append("| Model | Accuracy | Pomyłki |\n|---|---|---|")
    k = len(classes)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, model) in zip(axes, make_models(0).items()):
        y_pred = model.fit(X_tr, y_tr).predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        report.append(f"| {name} | {acc:.4f} | {int(np.sum(y_pred != y_te))} |")
        cm = confusion_matrix(y_te, y_pred, labels=classes)
        ax.imshow(cm, cmap="Blues")
        for i in range(k):
            for j in range(k):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(k), classes, rotation=20)
        ax.set_yticks(range(k), classes)
        ax.set_xlabel("przewidziana"); ax.set_ylabel("prawdziwa")
        ax.set_title(f"{name} (acc = {acc:.3f})")
    fig.tight_layout(); fig.savefig(out / "confusion_matrices.png", dpi=120); plt.close(fig)
    report.append("\n![](confusion_matrices.png)\n")

    # 2. Powtarzana CV i test.
    scores = {"własny": [], "sklearn": []}
    for rep in range(10):
        for train_idx, test_idx in stratified_kfold(y, n_splits=5, random_state=rep):
            for name, model in make_models(rep).items():
                model.fit(X[train_idx], y[train_idx])
                scores[name].append(accuracy_score(y[test_idx], model.predict(X[test_idx])))
    own, sk = np.array(scores["własny"]), np.array(scores["sklearn"])
    t_stat, t_p = stats.ttest_rel(own, sk)
    w_p = 1.0 if np.allclose(own - sk, 0) else stats.wilcoxon(own, sk, zero_method="zsplit").pvalue

    report.append("## 2. Walidacja krzyżowa 5-fold × 10 powtórzeń (50 wyników)\n")
    report.append("| Model | Średnia | Odch. std | Min | Max |\n|---|---|---|---|---|")
    for name, s in [("własny", own), ("sklearn", sk)]:
        report.append(f"| {name} | {s.mean():.4f} | {s.std(ddof=1):.4f} | {s.min():.4f} | {s.max():.4f} |")
    report.append(
        f"\nTest t dla prób zależnych: t = {t_stat:.3f}, p = {t_p:.3f}  \n"
        f"Test Wilcoxona: p = {w_p:.3f}  \n"
        f"Wniosek: {'brak istotnej statystycznie różnicy' if min(t_p, w_p) > 0.05 else 'różnica istotna statystycznie'} "
        f"(α = 0.05).\n")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.boxplot([own, sk], tick_labels=["własny", "sklearn"])
    ax.set_ylabel("accuracy"); ax.set_title("Accuracy w CV (50 foldów)")
    fig.tight_layout(); fig.savefig(out / "cv_boxplot.png", dpi=120); plt.close(fig)
    report.append("![](cv_boxplot.png)\n")

    # 3. Dokładność względem liczby drzew.
    n_trees = [1, 2, 5, 10, 20, 50, 100, 200]
    curves = {"własny": [], "sklearn": []}
    for n_t in n_trees:
        acc_n = {"własny": [], "sklearn": []}
        for rep in range(5):
            for train_idx, test_idx in stratified_kfold(y, n_splits=5, random_state=rep):
                for name, cls in [("własny", RandomForestClassifier), ("sklearn", SkRF)]:
                    m = cls(n_estimators=n_t, max_features="sqrt", random_state=rep)
                    m.fit(X[train_idx], y[train_idx])
                    acc_n[name].append(accuracy_score(y[test_idx], m.predict(X[test_idx])))
        for name in curves:
            curves[name].append(np.mean(acc_n[name]))
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, marker in [("własny", "o"), ("sklearn", "s")]:
        ax.plot(n_trees, curves[name], marker=marker, label=name)
    ax.set_xscale("log"); ax.set_xlabel("liczba drzew"); ax.set_ylabel("średnia accuracy (CV)")
    ax.legend(); ax.grid(alpha=0.3); ax.set_title("Accuracy vs liczba drzew")
    fig.tight_layout(); fig.savefig(out / "accuracy_vs_trees.png", dpi=120); plt.close(fig)
    report.append("## 3. Accuracy w funkcji liczby drzew\n")
    report.append("| Drzewa | " + " | ".join(map(str, n_trees)) + " |")
    report.append("|---|" + "---|" * len(n_trees))
    for name in curves:
        report.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in curves[name]) + " |")
    report.append("\n![](accuracy_vs_trees.png)\n")

    # 4. OOB
    own_oob = RandomForestClassifier(**PARAMS, oob_score=True, random_state=0).fit(X, y).oob_score_
    sk_oob = SkRF(**PARAMS, oob_score=True, random_state=0).fit(X, y).oob_score_
    report.append("## 4. OOB score (cały zbiór)\n")
    report.append(f"| Model | OOB |\n|---|---|\n| własny | {own_oob:.4f} |\n| sklearn | {sk_oob:.4f} |\n")

    # 5. Ważność cech.
    own_imp = RandomForestClassifier(**PARAMS, random_state=0).fit(X, y).feature_importances_
    sk_imp = SkRF(**PARAMS, random_state=0).fit(X, y).feature_importances_
    rho, rho_p = stats.spearmanr(own_imp, sk_imp)
    order = np.argsort(-(own_imp + sk_imp))          # od najważniejszej (średnio w obu modelach)
    shown = order[:TOP_K] if d > TOP_K else order
    names = [feature_names[i] for i in shown]

    fig, ax = plt.subplots(figsize=(8, 0.45 * len(shown) + 1.5))
    pos = np.arange(len(shown))[::-1]                # najważniejsza na górze
    ax.barh(pos + 0.2, own_imp[shown], 0.4, label="własny")
    ax.barh(pos - 0.2, sk_imp[shown], 0.4, label="sklearn")
    ax.set_yticks(pos, names); ax.set_xlabel("ważność (MDI)")
    ax.legend(loc="lower right")
    ax.set_title("Ważność cech" + (f" — top {TOP_K} z {d}" if d > TOP_K else ""))
    fig.tight_layout(); fig.savefig(out / "feature_importances.png", dpi=120); plt.close(fig)

    report.append("## 5. Ważność cech (Mean Decrease in Impurity)\n")
    if d > TOP_K:
        report.append(f"Pokazane {TOP_K} najważniejszych cech z {d}. "
                      f"Te cechy mają łącznie {own_imp[shown].sum():.0%} ważności u nas "
                      f"i {sk_imp[shown].sum():.0%} w sklearn.\n")
    report.append("| Cecha | własny | sklearn |\n|---|---|---|")
    for i in shown:
        report.append(f"| {feature_names[i]} | {own_imp[i]:.3f} | {sk_imp[i]:.3f} |")
    report.append(f"\nKorelacja rang Spearmana między ważnościami ze wszystkich {d} cech: "
                  f"ρ = {rho:.3f} (p = {rho_p:.2g}). "
                  "ρ bliskie 1 oznacza, że oba modele układają cechy w tej samej kolejności.\n")
    report.append("![](feature_importances.png)\n")

    # 6. Czas. 
    report.append(f"## 6. Czas (100 drzew, {len(y_tr)} próbek treningowych, "
                  f"{len(y_te)} testowych, średnia z 5 uruchomień)\n")
    report.append("| Model | fit [ms] | predict [ms] |\n|---|---|---|")
    times = {}
    for name, model in make_models(0).items():
        fit_t, pred_t = [], []
        for _ in range(5):
            t0 = time.perf_counter(); model.fit(X_tr, y_tr); fit_t.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); model.predict(X_te); pred_t.append(time.perf_counter() - t0)
        times[name] = (np.mean(fit_t), np.mean(pred_t))
        report.append(f"| {name} | {1000*times[name][0]:.1f} | {1000*times[name][1]:.1f} |")
    ratio = times["własny"][0] / times["sklearn"][0]
    if ratio < 1.3:
        report.append(
            f"\nCzasy uczenia są porównywalne (nasz / sklearn = {ratio:.1f}×). Drzewa są małe, "
            "więc u sklearn dominuje stały narzut na każde drzewo, a nie samo liczenie.\n")
    else:
        report.append(
            f"\nsklearn uczy się {ratio:.1f}× szybciej. Budowę drzewa ma w Cythonie (kod kompilowany), "
            "a u nas pętla po węzłach i rekurencja są w Pythonie. Im większe drzewa "
            "(więcej próbek i cech), tym bardziej ta różnica rośnie.\n")

    (out / "wyniki.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Porównanie własnego RF ze sklearn")
    parser.add_argument("--dataset", choices=list(DATASETS), default="iris")
    main(parser.parse_args().dataset)
