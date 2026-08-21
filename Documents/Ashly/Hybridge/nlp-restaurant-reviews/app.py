"""
FASE DE DESPLIEGUE (la producción).

  1. Carga el pipeline serializado una sola vez, al arrancar.
  2. Recibe texto nuevo por HTTP.
  3. Lo pasa por EL MISMO pipeline de limpieza + vectorización.
  4. Devuelve la predicción de forma instantánea.

Levantar el servicio:
    uvicorn app:app --reload
    # documentación interactiva en http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import joblib
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from src.preprocessing import spacy_preprocessor  # noqa: F401

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "pipeline_nlp.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"

ETIQUETAS = {0: "Negativa", 1: "Positiva"}

estado: dict = {"pipeline": None, "metadata": {}}

@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_PATH.exists():
        estado["pipeline"] = joblib.load(MODEL_PATH)
        print(f"[API] Pipeline cargado desde {MODEL_PATH}")
        if METADATA_PATH.exists():
            estado["metadata"] = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        print(f"[API] AVISO: no existe {MODEL_PATH}. Ejecuta:  python -m src.train")
    yield
    estado.clear()
    print("[API] Servicio detenido.")


app = FastAPI(
    title="API de Análisis de Sentimiento en Reseñas de Restaurantes",
    description=(
        "Fase de despliegue del pipeline de PLN: TF-IDF con lematización de spaCy "
        "+ Multinomial Naive Bayes. Clasifica una reseña como Positiva (1) o Negativa (0)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

class ReviewIn(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Reseña en inglés a clasificar",
        examples=["The food was absolutely amazing and tasty"],
    )


class BatchIn(BaseModel):
    texts: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Lista de reseñas a clasificar (máximo 100)",
        examples=[["Great service and delicious pasta", "The waiter was rude and slow"]],
    )


class PredictionOut(BaseModel):
    text: str
    prediction: int = Field(description="1 = le gustó, 0 = no le gustó")
    label: str
    confidence: float = Field(description="Probabilidad de la clase predicha (0-1)")
    processed_text: str = Field(description="Texto tal como lo 'lee' el modelo tras normalizar")


class BatchOut(BaseModel):
    results: List[PredictionOut]


def _get_pipeline():
    pipeline = estado.get("pipeline")
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo no está cargado. Ejecuta 'python -m src.train' y reinicia la API.",
        )
    return pipeline


def _predecir(textos: List[str]) -> List[PredictionOut]:
    pipeline = _get_pipeline()

    limpios = [t.strip() for t in textos]
    if any(not t for t in limpios):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Ninguna reseña puede estar vacía.",
        )

    predicciones = pipeline.predict(limpios)
    probabilidades = pipeline.predict_proba(limpios)

    return [
        PredictionOut(
            text=texto,
            prediction=int(pred),
            label=ETIQUETAS[int(pred)],
            confidence=round(float(max(proba)), 4),
            processed_text=spacy_preprocessor(texto),
        )
        for texto, pred, proba in zip(limpios, predicciones, probabilidades)
    ]

@app.get("/", tags=["Info"])
def raiz():
    """Tarjeta de presentación del servicio."""
    return {
        "servicio": app.title,
        "version": app.version,
        "documentacion": "/docs",
        "endpoints": {
            "POST /predict": "Clasifica una reseña",
            "POST /predict/batch": "Clasifica hasta 100 reseñas",
            "GET /health": "Estado del servicio y del modelo",
        },
    }


@app.get("/health", tags=["Info"])
def health():
    """Chequeo de salud: ¿está vivo el servicio y cargado el modelo?"""
    cargado = estado.get("pipeline") is not None
    return {
        "status": "ok" if cargado else "degraded",
        "modelo_cargado": cargado,
        "metadata": estado.get("metadata", {}),
    }


@app.post("/predict", response_model=PredictionOut, tags=["Predicción"])
def predict(payload: ReviewIn):
    """Recibe una reseña y devuelve su sentimiento."""
    return _predecir([payload.text])[0]


@app.post("/predict/batch", response_model=BatchOut, tags=["Predicción"])
def predict_batch(payload: BatchIn):
    """Recibe varias reseñas y devuelve una predicción por cada una."""
    return BatchOut(results=_predecir(payload.texts))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)