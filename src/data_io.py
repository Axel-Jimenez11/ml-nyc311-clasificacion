import json
import os
from datetime import datetime, timezone

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import API, CACHE, COLUMNS, QUERY, NUM_FEATURES, CAT_FEATURES, TARGET
from src.target import make_target


class Dataset:

    def load_data(self) -> dict:
        if CACHE.exists():
            payload = json.loads(CACHE.read_text())
            if payload["query"] != QUERY or payload["api"] != API:
                raise ValueError("La caché no corresponde a esta consulta. Renómbrala para descargar de nuevo.")
            return payload

        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])))
        token = os.environ.get("SOCRATA_APP_TOKEN")
        if token:
            session.headers["X-App-Token"] = token
        rows = []
        for offset in range(0, 100000, 5000):
            response = session.get(API, params={**QUERY, "$limit": 5000, "$offset": offset}, timeout=90)
            response.raise_for_status()
            page = response.json()
            if not isinstance(page, list):
                raise ValueError("Respuesta inesperada de Socrata.")
            rows.extend(page)
            if len(page) < 5000:
                break
        else:
            raise ValueError("Se alcanzó el límite de seguridad; no se guarda una muestra truncada.")
        if not rows:
            raise ValueError("La API no devolvió filas. Revisa la consulta.")
        payload = {"api": API, "query": QUERY,
                   "downloaded_at": datetime.now(timezone.utc).isoformat(), "rows": rows}
        CACHE.parent.mkdir(exist_ok=True)
        temporary = CACHE.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False))
        temporary.replace(CACHE)
        return payload

    def load_df(self) -> pd.DataFrame:
        payload = self.load_data()
        return pd.DataFrame(payload["rows"]).reindex(columns=COLUMNS)

    def load_df_target(self) -> pd.DataFrame:
        return make_target(self.load_df())


def split_xy(df: pd.DataFrame):
    return df[NUM_FEATURES + CAT_FEATURES], df[TARGET]