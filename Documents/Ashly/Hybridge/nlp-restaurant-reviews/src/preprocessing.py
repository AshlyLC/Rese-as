"""
Etapa 2 del pipeline de transformación: LIMPIEZA Y NORMALIZACIÓN.

Aquí definimos "cómo debe leer el texto la máquina": tokenizamos con spaCy,
descartamos stopwords/puntuación/ruido y normalizamos cada token a su lema
en minúsculas.

"""

from __future__ import annotations

from functools import lru_cache

import spacy

SPACY_MODEL = "en_core_web_sm"

_DISABLED_COMPONENTS = ["parser", "ner"]

_nlp = None


def get_nlp():
    """Carga perezosa (lazy) y en singleton del modelo de spaCy.

    Cargar el modelo cuesta ~1 segundo; hacerlo una sola vez evita pagar ese
    costo en cada request de la API.
    """
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load(SPACY_MODEL, disable=_DISABLED_COMPONENTS)
        except OSError as exc:  # modelo no descargado
            raise OSError(
                f"No se encontró el modelo '{SPACY_MODEL}'. "
                f"Ejecuta: python -m spacy download {SPACY_MODEL}"
            ) from exc
    return _nlp


@lru_cache(maxsize=20_000)
def spacy_preprocessor(text: str) -> str:
    """Convierte un texto crudo en una cadena normalizada de lemas.

    Optimización: la caché LRU evita re-analizar con spaCy un texto que ya se
    procesó. Durante la validación cruzada del entrenamiento cada reseña se
    preprocesa una sola vez (en vez de una por cada fold y cada combinación de
    hiperparámetros), y en producción las consultas repetidas se responden
    prácticamente al instante.

    Ejemplo:
        "The food was NOT tasty at all!!" -> "food tasty"

    Se pasa como `preprocessor=` a TfidfVectorizer, por eso devuelve un string
    y no una lista de tokens.
    """
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    doc = get_nlp()(text)

    tokens_limpios = [
        token.lemma_.lower().strip()
        for token in doc
        if not token.is_stop        # fuera "the", "was", "at"...
        and not token.is_punct      # fuera signos de puntuación
        and not token.is_space      # fuera saltos de línea y tabs
        and not token.like_num      # fuera números sueltos
        and len(token.lemma_.strip()) > 1
    ]

    return " ".join(tokens_limpios)


if __name__ == "__main__":
    ejemplos = [
        "The food was absolutely amazing and tasty!!",
        "Awful absolutely, I don't like beans.",
        "Waited 45 minutes for a cold pizza...",
    ]
    for e in ejemplos:
        print(f"{e!r}\n  -> {spacy_preprocessor(e)!r}\n")
