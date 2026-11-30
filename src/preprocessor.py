from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_FEATURES, NUM_FEATURES


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("imputer", KNNImputer(n_neighbors=5)), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="sin_dato")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])


def build_pipeline(model, params: dict | None = None) -> Pipeline:
    pipeline = Pipeline([("preprocessor", build_preprocessor()), ("model", clone(model))])
    if params:
        pipeline.set_params(**{f"model__{k}": v for k, v in params.items()})
    return pipeline