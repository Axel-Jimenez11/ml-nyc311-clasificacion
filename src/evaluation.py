import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src.config import MAIN_METRIC, METRICS
from src.data_io import split_xy
from src.models import MODELS, configurations
from src.preprocessor import build_pipeline


def compute_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def fit_and_score(pipeline, train, valid):
    X_train, y_train = split_xy(train)
    X_valid, y_valid = split_xy(valid)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_valid)
    y_score = pipeline.predict_proba(X_valid)[:, 1]
    return compute_metrics(y_valid, y_pred, y_score), y_valid, y_pred


def compare_models(folds) -> pd.DataFrame:
    rows = []
    for name, (model, _) in MODELS.items():
        for params in configurations(name):
            for i, (train, valid, _) in enumerate(folds, 1):
                scores, _, _ = fit_and_score(build_pipeline(model, params), train, valid)
                rows.append({"modelo": name, "params": json.dumps(params, sort_keys=True),
                             "corte": i, **scores})
    return pd.DataFrame(rows)


def best_configs(results: pd.DataFrame) -> pd.DataFrame:
    mean = results.groupby(["modelo", "params"], as_index=False)[METRICS].mean()
    best = mean.loc[mean.groupby("modelo")[MAIN_METRIC].idxmax()]
    return best.sort_values(MAIN_METRIC, ascending=False).reset_index(drop=True)


def results_of_best(results: pd.DataFrame, best: pd.DataFrame) -> pd.DataFrame:
    return results.merge(best[["modelo", "params"]], on=["modelo", "params"])


def evaluate_final(name: str, params: dict, final_train, test):
    pipeline = build_pipeline(MODELS[name][0], params)
    scores, y_true, y_pred = fit_and_score(pipeline, final_train, test)
    return pipeline, scores, confusion_matrix(y_true, y_pred)


def save_confusion_matrix(matrix, path) -> None:
    display = ConfusionMatrixDisplay(matrix, display_labels=["Más de 24 h", "Menos de 24 h"])
    display.plot(cmap="Blues", values_format="d")
    plt.title("Matriz de confusión en la prueba final")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()