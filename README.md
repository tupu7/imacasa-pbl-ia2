# IMACASA · PC12 Inyectado — Sistema de Inspección Visual IA (Entrega 2)

Servicio de inspección visual automatizada para la estación **PC12 (Inyectado)** de IMACASA, evolucionado del prototipo de Checkpoint 1 a una API de inferencia real en Docker con alcance **Modo (b): Detección y localización con bounding boxes**.

---

## 1. Alcance Declarado: Modo (b)

- **Modo `(b)` — Detección y localización**: devuelve el veredicto (`OK` o `DEFECTO`), confianza global y una lista de `detections` con cajas delimitadoras `[x, y, w, h]` en píxeles y `score` individual sobre anomalías en la unión hoja-mango (`mal_desbarbado` / rebaba, inclusiones en cuello y manchas de óxido en hoja).
- **Motor de visión (`app/detector.py`)**: pipeline OpenCV + análisis morfológico adaptativo (segmentación LAB/HSV de mango inyectado y hoja metálica, transformada de distancia + apertura morfológica en cuello, detección de inclusiones y anomalías cromáticas de óxido).

---

## 2. Endpoints de la API

| Endpoint | Autenticación | Descripción |
| :--- | :--- | :--- |
| `GET /health` | Ninguna | Healthcheck (`200 {"status": "ok"}`) |
| `GET /info` | HTTP Basic Auth | Metadatos (`equipo`, `estacion`, `version`, `modo: "b"`, `modelo`, `timestamp`) |
| `POST /predict` | HTTP Basic Auth | Recibe `file` (`multipart/form-data`) y devuelve JSON exacto Modo `(b)` |
| `GET /` | Ninguna (pide Basic Auth en UI) | Interfaz web mínima para demostración con dibujo de bounding boxes en `<canvas>` |
| `GET /dashboard` | Bearer Token (`APP_USERS`) | Dashboard multiestación (PC08 / PC10 / PC12), historial SQLite y metrología OpenCV |

---

## 3. Configuración y Ejecución

### A. Variables de entorno

```powershell
Copy-Item .env.example .env
```

Edita `.env` y define `TEAM`, `API_USER` y `API_PASS` (y opcionalmente `APP_SECRET` / `APP_USERS` para `/dashboard`).

### B. Ejecución con Docker (Recomendado para evaluación y demo)

```powershell
# Construir y levantar el servicio unificado en el puerto 8000
docker compose up -d --build

# Verificar logs y estado
docker compose ps
docker compose logs -f api
```

O directamente con `docker build` / `docker run`:

```powershell
docker build -t imacasa-pc12-api .
docker run -d --name imacasa-api -p 8000:8000 `
  -e TEAM="Equipo PC12" -e API_USER="equipo12" -e API_PASS="tu-clave-segura" `
  imacasa-pc12-api
```

### C. Ejecución local (sin Docker)

```powershell
pip install -r app/requirements.txt -r requirements-dev.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 4. Exposición por Túnel Público y Pruebas con `curl`

Con el contenedor corriendo en el puerto `8000`:

```powershell
cloudflared tunnel --url http://localhost:8000
```

Pruebas del contrato usando las imágenes reales incluidas en `samples/`:

```powershell
# 1. Healthcheck público (200)
curl.exe -i https://TU-URL.trycloudflare.com/health

# 2. Info sin credenciales (401) y con credenciales (200)
curl.exe -i https://TU-URL.trycloudflare.com/info
curl.exe -i -u equipo12:tu-clave-segura https://TU-URL.trycloudflare.com/info

# 3. Inferencia Modo (b) con muestras reales del repositorio
curl.exe -i -u equipo12:tu-clave-segura -F "file=@samples/machete_ok.jpg" https://TU-URL.trycloudflare.com/predict
curl.exe -i -u equipo12:tu-clave-segura -F "file=@samples/machete_defecto.jpg" https://TU-URL.trycloudflare.com/predict
curl.exe -i -u equipo12:tu-clave-segura -F "file=@samples/machete_fallo_color.jpg" https://TU-URL.trycloudflare.com/predict
```

---

## 5. Pruebas Automatizadas, Linter y CI/CD

```powershell
# Linter (Ruff)
ruff check app tests

# Suite completa de pruebas (contrato Entrega 2 + endpoints heredados)
pytest -v
```

El workflow `.github/workflows/ci.yml` ejecuta automáticamente en cada `push` o `pull_request`:
1. `ruff check app tests`
2. `pytest -v` (incluyendo pruebas de contrato en `tests/test_api.py` sobre `samples/`)
3. Construcción de la imagen Docker (`docker build`) y prueba de humo sobre `/health` e `/info`.
