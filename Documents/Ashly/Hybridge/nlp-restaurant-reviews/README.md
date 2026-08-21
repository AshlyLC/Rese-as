# Análisis de Sentimiento en Reseñas de Restaurantes — PLN de punta a punta

Proyecto de Procesamiento de Lenguaje Natural que implementa el pipeline de transformación
(Ingesta → Limpieza/Normalización → Vectorización → Modelado) y cierra la fase de despliegue
exponiendo el modelo entrenado como una API REST con FastAPI.

Clasificación binaria: dada una reseña en inglés, predice si al comensal le gustó (1) o no le gustó (0) la comida.

## Arquitectura

```
                    PIPELINE DE TRANSFORMACIÓN
  ┌──────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────┐
  │ Ingesta  │──▶│ Limpieza y   │──▶│Vectorización │──▶│ Modelado │
  │  (.tsv)  │   │Normalización │   │   (TF-IDF)   │   │  (MNB)   │
  └──────────┘   │   (spaCy)    │   └──────────────┘   └──────────┘
                 └──────────────┘

                     PIPELINE OPERATIVO
  ┌───────────────────────────┐        ┌──────────────────────────────┐
  │ FASE DE CONSTRUCCIÓN      │        │ FASE DE DESPLIEGUE           │
  │ src/train.py              │──────▶ │ app.py (FastAPI)             │
  │ entrena, evalúa, congela  │joblib  │ carga el pipeline y predice  │
  └───────────────────────────┘        └──────────────────────────────┘
```

### Ejemplo de request

```json
POST /predict
{ "text": "The food was absolutely amazing and the service was fast" }
```

### Ejemplo de response

```json
{
  "text": "The food was absolutely amazing and the service was fast",
  "prediction": 1,
  "label": "Positiva",
  "confidence": 0.8331,
  "processed_text": "food absolutely amazing service fast"
}
```

`processed_text` muestra el texto tal como lo "lee" el modelo después de la normalización:
es la mejor forma de explicar en el video qué hace la etapa de limpieza.

---
