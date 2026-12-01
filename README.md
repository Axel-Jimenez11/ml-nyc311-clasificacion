# Clasificación de solicitudes de NYC 311: ¿se cerrarán en menos de 24 horas?

Proyecto final de Introducción a la IA: Machine Learning y Procesamiento de Datos (CUGDL). Este README es el informe del experimento.

## Integrantes

| Integrante | Usuario de GitHub |
|---|---|
| Axel Salvador Jimenez Lopez | [Axel-Jimenez11](https://github.com/Axel-Jimenez11) |
| Diego Vazquez Hernandez | [diegovazquez5803-cyber](https://github.com/diegovazquez5803-cyber) |
| Miguel Angel Torres Monroy | [migueltorres5238](https://github.com/migueltorres5238) |
| Ana Patricia Ponce Santero | [anaponce5994-lang](https://github.com/anaponce5994-lang) |

## 1. Objetivo, fuente de datos y definición del target P_24h

**Objetivo.** Queríamos saber qué modelo predice mejor si una solicitud de NYC 311 se cierra en menos de 24 horas. La predicción se hace en el momento en que se registra la solicitud y solo con la información disponible hasta esa fecha.

**Fuente de datos.** Usamos el portal NYC Open Data, el conjunto «311 Service Requests» (API de Socrata, identificador `erm2-nwe9`): https://data.cityofnewyork.us/resource/erm2-nwe9.json. Tomamos una muestra de las solicitudes creadas en enero de 2025 cuya llave `unique_key` termina en 0. Las columnas que descargamos fueron: `unique_key`, `created_date`, `closed_date`, `complaint_type`, `borough`, `open_data_channel_type` y `location_type`.

**Target `P_24h`.** Lo calculamos como la diferencia entre `closed_date` y `created_date`. Vale 1 si la solicitud se cerró en menos de 24 horas y 0 si tardó 24 horas o más. Descartamos las solicitudes sin fecha de cierre y las que se cerraron en 150 segundos o menos.

**Variables disponibles al registrar la solicitud.** Tipo de solicitud (`complaint_type`), distrito (`borough`), canal de registro (`open_data_channel_type`), tipo de ubicación (`location_type`), día de la semana y hora; estos dos últimos los sacamos de `created_date`. `closed_date` no entra al modelo: solo sirve para armar la etiqueta, porque al registrar la solicitud todavía no se conoce.

**Tamaño de los datos.** Después de construir el target nos quedaron 33,908 solicitudes, creadas entre el 1 y el 31 de enero de 2025. El 56.6 % se cerró en menos de 24 horas.

| Solicitudes con target | Primera solicitud | Última solicitud | % que cierra en menos de 24 h |
|---:|:---|:---|---:|
| 33,908 | 2025-01-01 | 2025-01-31 | 56.6 |

## 2. Dependencias, obtención de los datos y reproducción

El proyecto corre con Python 3 (lo desarrollamos en Windows con PowerShell y VS Code). Las dependencias están en `requirements.txt` (pandas, numpy, scikit-learn, matplotlib, requests, tabulate y streamlit).

En Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
```

En Mac o Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train.py
```

La primera vez, `train.py` descarga la muestra desde la API y la guarda en `data/nyc311_enero2025.json` (no se versiona). Si la API limita las descargas, se puede definir la variable de entorno `SOCRATA_APP_TOKEN` con un token gratuito de NYC Open Data. Si la ciudad actualiza registros, los números pueden variar un poco entre descargas.

`train.py` imprime las tablas de resultados y guarda en `reports/` las tablas (`tablas.md` y archivos CSV) y la imagen de la matriz de confusión, y en `models/` el modelo final (no se versiona).

```text
.
├── README.md
├── requirements.txt
├── train.py                 # coordina todo el flujo
├── app.py                   # interfaz con Streamlit (opcional)
├── data/                    # caché de la API (no se versiona)
├── models/                  # modelo final generado por train.py (no se versiona)
├── notebooks/               # notebook de referencia del tema 04
├── reports/                 # tablas y gráficas generadas por train.py
└── src/
    ├── config.py            # parámetros: fechas, variables, cortes, métrica principal
    ├── target.py            # construcción de P_24h, hora y día de la semana
    ├── data_io.py           # descarga con caché y carga de datos
    ├── validation.py        # prueba final, cortes temporales y verificación de etiquetas
    ├── preprocessor.py      # imputación, escalado, codificación y pipeline
    ├── models.py            # referencia, modelos e hiperparámetros
    └── evaluation.py        # métricas, comparación, selección y evaluación final
```

## 3. Validación temporal

Ordenamos las solicitudes por fecha de creación. **Prueba final:** los últimos 7 días de datos; no los tocamos hasta el final. **Cortes:** con los días anteriores armamos 3 cortes de entrenamiento y validación. Cada validación dura 5 días y son consecutivas, justo antes de la prueba. El entrenamiento empieza el primer día de datos y crece en cada corte (ventana creciente), como en `TimeSeriesSplit` de scikit-learn, pero definido por fechas para controlar la brecha.

**Información disponible en cada corte.** Un modelo que predice en la fecha de corte solo conoce la etiqueta de las solicitudes que ya terminaron su ventana de 24 horas. Por eso, en cada corte entrenamos con solicitudes registradas al menos 24 horas antes de la fecha de corte: su etiqueta ya se conocía, porque se cerraron antes o ya cumplieron las 24 horas. `verify_labels_known` (en `src/validation.py`) lo comprueba con `assert` en cada corte y en la prueba final. La prueba final se entrena con todo lo anterior a esa misma brecha.

**Preprocesamiento.** Imputación, escalado y codificación se ajustan de nuevo con el entrenamiento de cada corte, dentro de un `Pipeline`, para no filtrar información de validación ni de prueba.

| Corte | Entrenamiento desde | Entrenamiento hasta | Solicitudes de entrenamiento | Evaluación desde | Evaluación hasta | Solicitudes de evaluación | % que cierra en menos de 24 h (evaluación) |
|:---|:---|:---|---:|:---|:---|---:|---:|
| Corte 1 | 2025-01-01 00:00 | 2025-01-09 00:00 | 10,089 | 2025-01-10 00:01 | 2025-01-14 23:58 | 5,915 | 64.6 |
| Corte 2 | 2025-01-01 00:00 | 2025-01-13 23:56 | 16,474 | 2025-01-15 00:05 | 2025-01-19 23:56 | 4,425 | 54.2 |
| Corte 3 | 2025-01-01 00:00 | 2025-01-19 00:00 | 21,133 | 2025-01-20 00:00 | 2025-01-24 23:58 | 5,878 | 44.0 |
| Prueba final | 2025-01-01 00:00 | 2025-01-23 23:59 | 26,573 | 2025-01-25 00:00 | 2025-01-31 23:59 | 6,141 | 57.1 |

En todos los casos el entrenamiento termina unas 24 horas antes de que empiece la evaluación (por ejemplo, el corte 1 entrena hasta el 9 de enero y se evalúa desde el 10), de modo que las etiquetas de entrenamiento ya se conocían en la fecha de corte. La proporción de solicitudes que se cierran en menos de 24 horas cambia de un bloque a otro (de 44.0 % a 64.6 %), así que los cortes no son iguales entre sí.

## 4. Modelos e hiperparámetros

Comparamos 11 configuraciones (incluida la referencia) en los mismos 3 cortes.

| Modelo | Hiperparámetros probados |
|---|---|
| Referencia (`DummyClassifier`) | Predice siempre la clase más frecuente |
| Regresión logística | `C` = 0.1, 1 y 10 |
| Bosque aleatorio | `max_depth` = 10 o sin límite; `min_samples_leaf` = 1 o 5; 100 árboles |
| KNN | `n_neighbors` = 5, 15 y 31 |

**Preprocesamiento.** Variable numérica (`hour`): imputación con `KNNImputer` y `StandardScaler`. Variables categóricas: imputación con la constante `sin_dato` y `OneHotEncoder` (las categorías nuevas se ignoran).

**Qué esperábamos de cada modelo.**

- **Referencia:** es el piso. Si un modelo no la supera, no aporta nada.
- **Regresión logística:** es simple, rápida y fácil de interpretar, y suele ser una base sólida con variables codificadas. Su limitación es que supone una relación lineal y no capta interacciones, como el tipo de solicitud combinado con la hora.
- **Bosque aleatorio:** capta relaciones no lineales e interacciones entre variables categóricas. Su limitación es que es más costoso y puede sobreajustarse, y sus probabilidades están menos calibradas.
- **KNN:** no supone una forma para la relación y capta patrones locales. Su limitación es que con muchas columnas codificadas las distancias pierden sentido y la predicción es lenta.

Dejamos fuera SVM por su costo de cómputo con miles de filas y muchas columnas codificadas.

**Selección.** Para cada modelo elegimos la configuración con mayor ROC AUC promedio en los 3 cortes. El modelo final es el mejor de esos, sin contar la referencia, y solo ese se evalúa en la prueba final.

## 5. Resultados

**Métrica principal: ROC AUC.** La definimos en `src/config.py` antes de comparar los modelos. Mide qué tan bien se ordenan las solicitudes de menos a más probables de cerrarse en menos de 24 horas, sin depender de un umbral ni del balance de clases. La referencia obtiene 0.5.

**Por qué no F1.** En estos datos la clase «se cierra en menos de 24 horas» domina: es el 56.6 % del total y el 57.1 % de la prueba final. Una referencia que siempre responde «sí» obtiene en la prueba final un recall de 1 y un F1 de 0.727 sin aprender nada, mientras que su ROC AUC es 0.5. Por eso reportamos F1, pero no la elegimos como métrica principal. Precision, recall, F1 y accuracy se reportan como apoyo.

**Mejor configuración de cada modelo** (promedio de los 3 cortes de validación; la elección se hizo con ROC AUC):

| Modelo | Hiperparámetros | Accuracy | Precision | Recall | F1 | ROC AUC |
|:---|:---|---:|---:|---:|---:|---:|
| Bosque aleatorio | `max_depth` = sin límite, `min_samples_leaf` = 5 | 0.8850 | 0.9512 | 0.8212 | 0.8808 | **0.9391** |
| Regresión logística | `C` = 10 | 0.8872 | 0.9450 | 0.8313 | 0.8835 | 0.9335 |
| KNN | `n_neighbors` = 31 | 0.8622 | 0.9138 | 0.8153 | 0.8616 | 0.9189 |
| Referencia | clase más frecuente | 0.5427 | 0.5427 | 1.0000 | 0.6997 | 0.5000 |

El bosque aleatorio obtuvo el mayor ROC AUC promedio, aunque la diferencia con la regresión logística es pequeña (0.006). La regresión logística tiene un accuracy y un F1 un poco mayores, pero la métrica principal se definió de antemano y es la que decide.

**Desempeño por corte de la mejor configuración de cada modelo:**

| Modelo | Corte | Accuracy | Precision | Recall | F1 | ROC AUC |
|:---|---:|---:|---:|---:|---:|---:|
| Referencia | 1 | 0.6460 | 0.6460 | 1.0000 | 0.7849 | 0.5000 |
| Referencia | 2 | 0.5419 | 0.5419 | 1.0000 | 0.7029 | 0.5000 |
| Referencia | 3 | 0.4401 | 0.4401 | 1.0000 | 0.6112 | 0.5000 |
| Regresión logística | 1 | 0.9138 | 0.9547 | 0.9097 | 0.9317 | 0.9572 |
| Regresión logística | 2 | 0.8689 | 0.9320 | 0.8178 | 0.8712 | 0.9301 |
| Regresión logística | 3 | 0.8789 | 0.9484 | 0.7665 | 0.8478 | 0.9132 |
| Bosque aleatorio | 1 | 0.9068 | 0.9666 | 0.8864 | 0.9248 | 0.9592 |
| Bosque aleatorio | 2 | 0.8712 | 0.9403 | 0.8140 | 0.8726 | 0.9370 |
| Bosque aleatorio | 3 | 0.8768 | 0.9468 | 0.7630 | 0.8450 | 0.9210 |
| KNN | 1 | 0.8690 | 0.9440 | 0.8474 | 0.8931 | 0.9166 |
| KNN | 2 | 0.8585 | 0.9046 | 0.8261 | 0.8636 | 0.9275 |
| KNN | 3 | 0.8590 | 0.8928 | 0.7723 | 0.8282 | 0.9127 |

Los tres modelos empeoran del corte 1 al corte 3 (el ROC AUC del bosque aleatorio baja de 0.959 a 0.921), y el recall cae en los tres. El corte 3 es también el que menos solicitudes rápidas tiene (44.0 %).

**Resultado en la prueba final** (modelo elegido, entrenado con todo lo anterior a la brecha, evaluado una sola vez):

| Modelo | Accuracy | Precision | Recall | F1 | ROC AUC |
|:---|---:|---:|---:|---:|---:|
| Bosque aleatorio | 0.8621 | 0.9425 | 0.8079 | 0.8700 | 0.9319 |
| Referencia | 0.5712 | 0.5712 | 1.0000 | 0.7271 | 0.5000 |

**Matriz de confusión en la prueba final** (6,141 solicitudes; la clase positiva es «se cierra en menos de 24 horas»):

![Matriz de confusión](reports/matriz_confusion.png)

| | Predicho: más de 24 h | Predicho: menos de 24 h |
|:---|---:|---:|
| **Real: más de 24 h** | 2,460 (verdaderos negativos) | 173 (falsos positivos) |
| **Real: menos de 24 h** | 674 (falsos negativos) | 2,834 (verdaderos positivos) |

**Qué significa cada error.** Un **falso positivo** es una solicitud que el modelo predijo rápida y tardó 24 horas o más: se genera una expectativa de atención rápida que no se cumple. Un **falso negativo** es una solicitud que se predijo lenta y se cerró en menos de 24 horas: se subestima la rapidez de atención. Un **verdadero positivo** y un **verdadero negativo** son las predicciones correctas de cada clase.

**Lectura de la matriz.** El modelo se equivoca más por falsos negativos (674) que por falsos positivos (173). Dicho de otra forma, deja pasar como lentas el 19.2 % de las solicitudes que sí se cerraron en menos de 24 horas (674 de 3,508), y solo califica como rápidas por error el 6.6 % de las que tardaron más (173 de 2,633). Cuando predice «menos de 24 horas» acierta el 94.3 % de las veces (precision de 0.9425).

## 6. Conclusión

Elegimos el bosque aleatorio (100 árboles, sin límite de profundidad y con al menos 5 muestras por hoja) porque obtuvo el mayor ROC AUC promedio en los 3 cortes: 0.939, contra 0.934 de la regresión logística, 0.919 de KNN y 0.5 de la referencia. La ventaja sobre la regresión logística es pequeña, así que esta última sería una alternativa casi igual de buena y más fácil de interpretar.

En la prueba final, que evaluamos una sola vez, el bosque aleatorio alcanzó un ROC AUC de 0.932, un accuracy de 0.862 y un F1 de 0.870, frente a 0.5, 0.571 y 0.727 de la referencia. El resultado es parecido al de los cortes de validación (de 0.921 a 0.959), así que no hay señal de que la elección de hiperparámetros se haya ajustado de más a la validación. La mejora sobre la referencia es clara en todas las métricas, también en F1, aunque ahí la referencia ya parte de un valor alto por el desbalance de clases.

El error que más pesa son los falsos negativos: 674 contra 173 falsos positivos. El modelo es conservador: casi no promete rapidez que no se cumple, pero no detecta una de cada cinco solicitudes que sí se cierran pronto. Cuál error es más costoso depende del uso. Si el objetivo es no generar expectativas falsas, este comportamiento es favorable; si el objetivo es identificar todas las solicitudes rápidas, convendría bajar el umbral de 0.5, a costa de más falsos positivos.

El modelo sirve como estimación a partir de la información disponible al registrar la solicitud, pero tiene límites. El desempeño bajó en los cortes más tardíos, sobre todo el recall, y solo lo probamos con un mes de datos, así que no podemos saber si eso se debe a un cambio de temporada o a otra causa. Con más tiempo habría que probar otros meses y ajustar el umbral según el costo de cada error.

## 7. Limitaciones

- Usamos un solo mes (enero de 2025) y una muestra reducida de las solicitudes. Los resultados pueden cambiar en otros meses o con más datos.
- Solo hay solicitudes con fecha de cierre; las que siguen abiertas se excluyen, y eso puede favorecer a las que se resuelven rápido.
- La prueba final cubre una sola semana y los 3 cortes de validación son pocos para estimar la variabilidad. La proporción de solicitudes rápidas cambia entre cortes (de 44.0 % a 64.6 %).
- Las rejillas de hiperparámetros son pequeñas y no usamos validación cruzada anidada.
- Las clases se predicen con el umbral de 0.5; no lo ajustamos según el costo de cada error.
- La diferencia de ROC AUC entre el bosque aleatorio y la regresión logística (0.006) es pequeña y no comprobamos si es estadísticamente significativa.
- Si la ciudad actualiza registros, una nueva descarga puede dar números ligeramente distintos.

## 8. Tabla de contribuciones

| Integrante | Usuario de GitHub | Contribución | Commit | PR | Revisó |
|---|---|---|---|---|---|
| Axel Salvador Jimenez Lopez | Axel-Jimenez11 | Bloque 1: configuración, target y carga de datos | `d6376c5` | #1 | Diego Vazquez Hernandez |
| Diego Vazquez Hernandez | diegovazquez5803-cyber | Bloque 2: validación temporal | `d0e1a5e` | #2 | Axel Salvador Jimenez Lopez |
| Miguel Angel Torres Monroy | migueltorres5238 | Bloque 3: preprocesamiento y pipeline | `d593e3c` | #3 | Ana Patricia Ponce Santero |
| Ana Patricia Ponce Santero | anaponce5994-lang | Bloque 4: modelos | `1ef1f12` | #4 | Miguel Angel Torres Monroy |
| Axel Salvador Jimenez Lopez | Axel-Jimenez11 | Bloque 5: evaluación, entrenamiento y reportes | `f19b96f` | #5 | Diego Vazquez Hernandez |
| Axel Salvador Jimenez Lopez | Axel-Jimenez11 | Interfaz con Streamlit | `1a5b59a` | #6 | Miguel Angel Torres Monroy |
| Ana Patricia Ponce Santero | anaponce5994-lang | README final: resultados, conclusión y tabla de contribuciones, y su subida al repositorio | el del PR de la rama `docs/readme-final` | el del PR de esa rama | Axel Salvador Jimenez Lopez |

Los códigos de commit son los de los commits originales de cada autor (los PR se fusionaron con «Create a merge commit»). Un README no puede incluir el código de su propio commit, por eso la última fila remite al PR que lo subió. En el historial de Git, el commit `d0e1a5e` aparece con el nombre «Art Deco» (la configuración por defecto del equipo de Diego) y el commit `1ef1f12` con un correo no válido; por eso GitHub no los vincula a sus perfiles. Los PR #2 y #4 confirman quiénes los escribieron.

## 9. Interfaz gráfica con Streamlit (opcional)

La interfaz carga el modelo final y estima la probabilidad de que una solicitud nueva se cierre en menos de 24 horas. Primero se ejecuta `python train.py` (para generar `models/modelo_final.joblib`) y después:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

Se abre en http://localhost:8501. Se eligen el tipo de solicitud, el distrito, el canal de registro, el tipo de ubicación, el día de la semana y la hora, y al pulsar **Predecir** se muestra la probabilidad y si se espera que se cierre en menos de 24 horas.

![Interfaz](reports/interfaz.png)
