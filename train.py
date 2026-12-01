import json

import joblib
import pandas as pd

from src.config import MAIN_METRIC, METRICS, MODELS_DIR, REPORTS_DIR
from src.data_io import Dataset
from src.evaluation import (best_configs, compare_models, evaluate_final,
                            results_of_best, save_confusion_matrix)
from src.validation import make_splits, summary_table

pd.options.display.width = 200
pd.options.display.max_columns = 20


def show(title, table):
    print(f"\n{title}")
    print(table.round(4).to_string(index=False))


def save_markdown(tables):
    parts = [f"## {title}\n\n{table.round(4).to_markdown(index=False)}\n" for title, table in tables.items()]
    (REPORTS_DIR / "tablas.md").write_text("\n".join(parts), encoding="utf-8")


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    df = Dataset().load_df_target()
    print(f"Solicitudes con target: {len(df):,} | {df['created_date'].min()} a {df['created_date'].max()}")
    print(f"Proporción que cierra en menos de 24 h: {df['P_24h'].mean():.3f}")
    data_summary = pd.DataFrame([{"solicitudes_con_target": len(df), "primera_solicitud": df["created_date"].min().strftime("%Y-%m-%d"), "ultima_solicitud": df["created_date"].max().strftime("%Y-%m-%d"), "pct_cierre_24h": round(100 * df["P_24h"].mean(), 1)}])

    folds, final_train, test, test_start = make_splits(df)
    summary = summary_table(folds, final_train, test)
    show("Cortes temporales", summary)
    summary.to_csv(REPORTS_DIR / "cortes_temporales.csv", index=False)

    results = compare_models(folds)
    best = best_configs(results)
    show(f"Mejor configuración por modelo (promedio de los cortes, métrica principal: {MAIN_METRIC})", best)
    show("Desempeño por corte de la mejor configuración", results_of_best(results, best).drop(columns="params"))
    results.to_csv(REPORTS_DIR / "resultados_por_corte.csv", index=False)
    best.to_csv(REPORTS_DIR / "mejores_configuraciones.csv", index=False)

    chosen = best[best["modelo"] != "Referencia"].iloc[0]
    name, params = chosen["modelo"], json.loads(chosen["params"])
    print(f"\nModelo elegido: {name} {params}")

    pipeline, test_scores, matrix = evaluate_final(name, params, final_train, test)
    _, baseline_scores, _ = evaluate_final("Referencia", {}, final_train, test)
    final = pd.DataFrame([{"modelo": name, **test_scores}, {"modelo": "Referencia", **baseline_scores}])
    show("Resultado en la prueba final", final)
    final.to_csv(REPORTS_DIR / "resultado_final.csv", index=False)

    tn, fp, fn, tp = matrix.ravel()
    print(f"\nMatriz de confusión: VN={tn} FP={fp} FN={fn} VP={tp}")
    save_confusion_matrix(matrix, REPORTS_DIR / "matriz_confusion.png")
    save_markdown({
        "Datos": data_summary,
        "Cortes temporales": summary,
        "Mejor configuración por modelo": best,
        "Desempeño por corte": results_of_best(results, best).drop(columns="params"),
        "Resultado en la prueba final": final,
        "Matriz de confusión": pd.DataFrame(matrix, index=["Real: más de 24 h", "Real: menos de 24 h"],
                                            columns=["Predicho: más de 24 h", "Predicho: menos de 24 h"]).reset_index(names="")
    })
    joblib.dump(pipeline, MODELS_DIR / "modelo_final.joblib")


if __name__ == "__main__":
    main()