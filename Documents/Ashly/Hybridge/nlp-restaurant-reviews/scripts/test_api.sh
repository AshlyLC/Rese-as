#!/usr/bin/env bash
# Pruebas del servicio con cURL. Funciona en Git Bash (Windows), macOS y Linux.
#
# Uso:
#   1) En una terminal:  uvicorn app:app --reload
#   2) En otra terminal: bash scripts/test_api.sh
#
# Este script es la evidencia "petición externa" que pide la tarea: no usa Python,
# solo HTTP contra el servicio levantado.

set -u
API="${API:-http://127.0.0.1:8000}"

linea() { printf '\n\033[1;36m== %s ==\033[0m\n' "$1"; }

linea "1. Health check (GET /health)"
curl -s "$API/health"
echo

linea "2. Reseña positiva (POST /predict)"
curl -s -X POST "$API/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "The food was absolutely amazing and the service was fast"}'
echo

linea "3. Reseña negativa (POST /predict)"
curl -s -X POST "$API/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Awful experience, the pizza was cold and the waiter was rude"}'
echo

linea "4. Lote de reseñas (POST /predict/batch)"
curl -s -X POST "$API/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Great value for money, will come back", "I would never eat here again", "The dessert was delicious"]}'
echo

linea "5. Manejo de error: texto vacío (debe responder 422)"
curl -s -w "\nHTTP status: %{http_code}\n" -X POST "$API/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": ""}'

printf '\n\033[1;32mPruebas finalizadas.\033[0m Documentación interactiva: %s/docs\n' "$API"
