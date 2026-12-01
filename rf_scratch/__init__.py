"""
Pakiet rf_scratch — las losowy napisany od zera (tylko NumPy).

Ten plik sprawia, że katalog rf_scratch/ jest pakietem Pythona, i wystawia
najważniejsze klasy/funkcje na wierzch, żeby można było pisać krótko:
    from rf_scratch import RandomForestClassifier
zamiast:
    from rf_scratch.forest import RandomForestClassifier
"""
from .tree import DecisionTreeClassifier, gini, entropy
from .forest import RandomForestClassifier
from .metrics import accuracy_score, confusion_matrix, train_test_split, stratified_kfold
from .data import load_iris, FEATURE_NAMES

# __all__ = lista nazw eksportowanych przy "from rf_scratch import *".
__all__ = [
    "DecisionTreeClassifier", "RandomForestClassifier", "gini", "entropy",
    "accuracy_score", "confusion_matrix", "train_test_split", "stratified_kfold",
    "load_iris", "FEATURE_NAMES",
]
