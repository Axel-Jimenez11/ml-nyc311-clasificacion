import pandas as pd

from src.config import DATE_COL, CLOSE_COL, TARGET, TEST_DAYS, VALID_DAYS, N_SPLITS, GAP_HOURS

def split_final_test(df: pd.DataFrame):
    last_day = df[DATE_COL].max().normalize()
    test_start = last_day - pd.Timedelta(days=TEST_DAYS - 1)
    dev = df[df[DATE_COL] < test_start]
    test = df[df[DATE_COL] >= test_start]
    return dev, test, test_start


def temporal_folds(dev: pd.DataFrame, test_start: pd.Timestamp):
    gap = pd.Timedelta(hours=GAP_HOURS)
    folds = []
    for k in range(N_SPLITS):
        valid_end = test_start - pd.Timedelta(days=VALID_DAYS * (N_SPLITS - 1 - k))
        valid_start = valid_end - pd.Timedelta(days=VALID_DAYS)
        train = dev[dev[DATE_COL] <= valid_start - gap]
        valid = dev[(dev[DATE_COL] >= valid_start) & (dev[DATE_COL] < valid_end)]
        folds.append((train, valid, valid_start))
    return folds


def verify_labels_known(train: pd.DataFrame, cutoff: pd.Timestamp) -> None:
    known_at = pd.concat(
        [train[CLOSE_COL], train[DATE_COL] + pd.Timedelta(hours=GAP_HOURS)], axis=1
    ).min(axis=1)
    assert known_at.max() <= cutoff, "Hay etiquetas de entrenamiento que aún no se conocían en la fecha de corte"
    assert train[DATE_COL].max() < cutoff, "El entrenamiento se traslapa con la validación"


def make_splits(df: pd.DataFrame):
    dev, test, test_start = split_final_test(df)
    folds = temporal_folds(dev, test_start)
    final_train = dev[dev[DATE_COL] <= test_start - pd.Timedelta(hours=GAP_HOURS)]
    for train, _, cutoff in folds:
        verify_labels_known(train, cutoff)
    verify_labels_known(final_train, test_start)
    return folds, final_train, test, test_start


def fmt(timestamp: pd.Timestamp) -> str:
    return timestamp.strftime("%Y-%m-%d %H:%M")


def summary_table(folds, final_train, test) -> pd.DataFrame:
    rows = []
    for i, (train, valid, _) in enumerate(folds, 1):
        rows.append({
            "corte": f"Corte {i}",
            "entrenamiento_desde": fmt(train[DATE_COL].min()), "entrenamiento_hasta": fmt(train[DATE_COL].max()),
            "n_entrenamiento": len(train),
            "evaluacion_desde": fmt(valid[DATE_COL].min()), "evaluacion_hasta": fmt(valid[DATE_COL].max()),
            "n_evaluacion": len(valid), "pct_cierre_24h": round(100 * valid[TARGET].mean(), 1),
        })
    rows.append({
        "corte": "Prueba final",
        "entrenamiento_desde": fmt(final_train[DATE_COL].min()), "entrenamiento_hasta": fmt(final_train[DATE_COL].max()),
        "n_entrenamiento": len(final_train),
        "evaluacion_desde": fmt(test[DATE_COL].min()), "evaluacion_hasta": fmt(test[DATE_COL].max()),
        "n_evaluacion": len(test), "pct_cierre_24h": round(100 * test[TARGET].mean(), 1),
    })
    return pd.DataFrame(rows)