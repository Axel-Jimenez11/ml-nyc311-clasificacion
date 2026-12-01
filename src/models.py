from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier

from src.config import SEED

MODELS = {
    "Referencia": (DummyClassifier(strategy="most_frequent"), {}),
    "Regresion logistica": (LogisticRegression(max_iter=1000), {"C": [0.1, 1, 10]}),
    "Bosque aleatorio": (
        RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        {"max_depth": [10, None], "min_samples_leaf": [1, 5]},
    ),
    "KNN": (KNeighborsClassifier(), {"n_neighbors": [5, 15, 31]}),
}


def configurations(name: str) -> list[dict]:
    return list(ParameterGrid(MODELS[name][1]))
