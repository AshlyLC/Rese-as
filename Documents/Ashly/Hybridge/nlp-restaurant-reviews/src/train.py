"""
FASE DE CONSTRUCCIÓN (el laboratorio).

Recorre el pipeline de transformación completo sobre datos históricos:

    Ingesta -> Limpieza/Normalización -> Vectorización -> Modelado

y termina "congelando" el pipeline entrenado en disco (models/pipeline_nlp.joblib)
para que la fase de despliegue (app.py) solo tenga que cargarlo y predecir.

Uso:
    python -m src.train
    python -m src.train --no-tuning          # entrena directo, sin GridSearch
    python -m src.train --data data/otro.tsv
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocessing import spacy_preprocessor

# --- Rutas del proyecto (independientes del directorio desde el que ejecutes) ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Restaurant_Reviews.tsv"
MODEL_PATH = BASE_DIR / "models" / "pipeline_nlp.joblib"
METADATA_PATH = BASE_DIR / "models" / "metadata.json"

RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# 1. INGESTA
# ---------------------------------------------------------------------------
def cargar_corpus(ruta: Path) -> pd.DataFrame:
    """Adquisición del corpus. El reto aquí es solo el formato: TSV en vez de CSV."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No encontré el corpus en '{ruta}'.\n"
            "Coloca Restaurant_Reviews.tsv dentro de la carpeta data/."
        )

    # quoting=3 (QUOTE_NONE) evita que las comillas dentro de una reseña
    # rompan el parseo de la línea. Detalle clásico de este dataset.
    df = pd.read_csv(ruta, sep="\t", quoting=3)

    faltantes = {"Review", "Liked"} - set(df.columns)
    if faltantes:
        raise ValueError(f"El TSV no tiene las columnas esperadas, faltan: {faltantes}")

    df = df.dropna(subset=["Review", "Liked"]).drop_duplicates(subset=["Review"])
    df["Liked"] = df["Liked"].astype(int)

    print(f"[Ingesta] Corpus cargado: {len(df)} documentos")
    print(f"[Ingesta] Distribución de clases:\n{df['Liked'].value_counts().to_string()}\n")
    return df


# ---------------------------------------------------------------------------
# 2, 3 y 4. LIMPIEZA + VECTORIZACIÓN + MODELADO, empaquetados en un Pipeline
# ---------------------------------------------------------------------------
def construir_pipeline() -> Pipeline:
    """El pipeline ES el producto: encapsula todo el flujo texto -> predicción."""
    return Pipeline(
        [
            (
                "vectorizacion",
                TfidfVectorizer(
                    preprocessor=spacy_preprocessor,  # etapa de limpieza/normalización
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("modelado", MultinomialNB()),
        ]
    )


PARAM_GRID = {
    "vectorizacion__ngram_range": [(1, 1), (1, 2)],
    "vectorizacion__min_df": [1, 2],
    "vectorizacion__sublinear_tf": [True, False],
    "modelado__alpha": [0.1, 0.5, 1.0],
}


def main(data_path: Path, usar_tuning: bool) -> None:
    df = cargar_corpus(data_path)

    X = df["Review"]
    y = df["Liked"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[Split] Entrenamiento: {len(X_train)} | Prueba: {len(X_test)}\n")

    pipeline_nlp = construir_pipeline()

    if usar_tuning:
        print("[Construcción] Buscando hiperparámetros (GridSearchCV, cv=5)...")
        busqueda = GridSearchCV(
            pipeline_nlp,
            PARAM_GRID,
            cv=5,
            scoring="f1",
            n_jobs=1,  # spaCy + caché LRU no se comparten entre procesos
            verbose=1,
        )
        busqueda.fit(X_train, y_train)
        pipeline_nlp = busqueda.best_estimator_
        print(f"\n[Construcción] Mejores parámetros: {busqueda.best_params_}")
        print(f"[Construcción] Mejor F1 en validación cruzada: {busqueda.best_score_:.4f}\n")
    else:
        print("[Construcción] Entrenando modelo...")
        pipeline_nlp.fit(X_train, y_train)

    # --- Evaluación sobre datos nunca vistos ---
    print("[Evaluación] Resultados sobre el conjunto de prueba:\n")
    predicciones = pipeline_nlp.predict(X_test)
    print(classification_report(y_test, predicciones, target_names=["No le gustó", "Le gustó"]))
    print("Matriz de confusión (filas = real, columnas = predicho):")
    print(confusion_matrix(y_test, predicciones), "\n")

    accuracy = accuracy_score(y_test, predicciones)
    f1 = f1_score(y_test, predicciones)

    vocabulario = len(pipeline_nlp.named_steps["vectorizacion"].vocabulary_)

    # --- Prueba de humo antes de congelar ---
    print("[Sanity check] Predicciones sobre reseñas nuevas:")
    nuevas = [
        "The food was absolutely amazing and tasty",
        "Awful absolutely, i don't like beans",
        "I think it was ok",
        "I've truly never had a dinner like that",
    ]
    for texto, pred in zip(nuevas, pipeline_nlp.predict(nuevas)):
        etiqueta = "Positiva" if pred == 1 else "Negativa"
        print(f"  '{texto}' -> {etiqueta}")

    # --- Congelado del modelo (puente hacia la fase de despliegue) ---
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline_nlp, MODEL_PATH)

    metadata = {
        "entrenado_en": datetime.now().isoformat(timespec="seconds"),
        "corpus": data_path.name,
        "n_documentos": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "modelo": type(pipeline_nlp.named_steps["modelado"]).__name__,
        "tamano_vocabulario": vocabulario,
        "accuracy_test": round(float(accuracy), 4),
        "f1_test": round(float(f1), 4),
        "params": {k: str(v) for k, v in pipeline_nlp.get_params(deep=False).items()},
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[Despliegue] Pipeline congelado en: {MODEL_PATH}")
    print(f"[Despliegue] Metadata en:            {METADATA_PATH}")
    print(f"[Despliegue] Accuracy={accuracy:.4f} | F1={f1:.4f} | Vocabulario={vocabulario}")
    print("\nSiguiente paso:  uvicorn app:app --reload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena el pipeline de PLN y lo serializa.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="Ruta al corpus TSV")
    parser.add_argument(
        "--no-tuning",
        action="store_true",
        help="Omite GridSearchCV y entrena con los parámetros por defecto (más rápido)",
    )
    args = parser.parse_args()

    main(args.data, usar_tuning=not args.no_tuning)
