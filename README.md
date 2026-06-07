# Proyecto1 - ML Detector de Spam

Proyecto de clasificacion de spam con Python, FastAPI, scikit-learn y Docker.

## Docker Hub
- `spamia-spam-api:latest`
- `spamia-spam-web:latest`

## Puertos locales
- Frontend: `http://localhost:8080`
- API: `http://localhost:8000`

## Incluye
 - Entrenamiento del clasificador en `SpamIA/code.py`
 - API en `SpamIA/predict.py`
 - Frontend en `SpamIA/web/miWeb.html`
 - Contenedor frontend con Nginx en `SpamIA/web/Dockerfile`
 - Dependencias en `SpamIA/requirements.txt`
 - Contenedorizacion con `SpamIA/Dockerfile` y `docker-compose.yml`
 - Documentacion tecnica local en `MEMORIA_PROYECTO.md` (no versionada)

## Nota
Se ignoran entornos virtuales, caches y artefactos generados como `*.joblib`.