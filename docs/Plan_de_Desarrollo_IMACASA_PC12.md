# Plan de Desarrollo e Ingeniería: Sistema de Inspección Visual Asistida por IA para la Estación PC12 (Inyectado) — IMACASA

---

## Portada

- **Institución / Curso:** Instituto Kriete de Ingeniería y Ciencias (Key) · Ingeniería de la IA
- **Proyecto:** Inspección visual de defectos asistida por IA en una línea de producción de machetes (IMACASA) — Entrega 2
- **Estación Asignada:** PC12 — Inyectado (con arquitectura integrada para PC08 Enderezado y PC10 Montaje)
- **Alcance Declarado:** Modo **(b)** — Detección y localización (`verdict`, `confidence`, `mode: "b"`, `detections` con `bbox` y `score`)
- **Equipo / Integrantes:** `[COMPLETAR: Nombre del equipo y lista de integrantes]`
- **Repositorio GitHub:** https://github.com/tupu7/imacasa-pbl-ia2
- **URL del Túnel Público (Servicio Activo):** `[COMPLETAR: https://<subdominio>.trycloudflare.com]`
- **Credenciales Basic Auth (Evaluación en Vivo):** Usuario: `[COMPLETAR: API_USER]` | Contraseña: `[COMPLETAR: API_PASS]`
- **Fecha:** 28 de noviembre de 2026

---

## Resumen Ejecutivo

Este documento presenta la evolución del prototipo del Checkpoint 1 hacia una solución funcional mínima en Docker y un plan de ingeniería ejecutable por IMACASA a 6 meses para automatizar la inspección de calidad en la estación **PC12 (Inyectado)**, integrando en su arquitectura a las estaciones **PC08 (Enderezado)** y **PC10 (Montaje)**.

El servicio de inferencia expuesto mediante API REST (`GET /health`, `GET /info`, `POST /predict`) y una interfaz web demostrativa (`GET /` y `GET /dashboard`) opera bajo el **Modo (b): Detección y localización con bounding boxes**. Esta decisión responde directamente a la evidencia empírica obtenida sobre las **575 fotografías reales de PC12** (`913` imágenes en total entre las tres estaciones), donde la ausencia de iluminación controlada y de un conjunto masivo de cajas etiquetadas por clase hace inviable sostener de forma honesta un detector multiclase supervisado (Modo c) en fase demo, mientras que el Modo (b) entrega valor operativo inmediato al localizar exactamente dónde aparece la anomalía sobre la pieza.

---

## 1. Alcance del Detector y Justificación Técnica

### 1.1 Selección Explícita: Modo (b) — Detección y Localización

El sistema declara e implementa el **Modo `(b)`**: para cada imagen enviada a `POST /predict`, devuelve un veredicto global (`"OK"` o `"DEFECTO"`), una confianza agregada en `[0.0, 1.0]`, las dimensiones de la imagen, la latencia de inferencia en milisegundos y una lista `detections` con las coordenadas `[x, y, w, h]` en píxeles (esquina superior izquierda, ancho y alto) y el puntaje individual de cada región anómala detectada, **sin emitir el campo `label`**.

### 1.2 Comparativa de Modos frente al Dataset Real de PC12

| Criterio | Modo (a) Pass/Fail | **Modo (b) Detección + Localización (Elegido)** | Modo (c) Detección + Clase + Localización |
| :--- | :--- | :--- | :--- |
| **Salida al operador QA** | Solo `OK` / `DEFECTO` | `OK` / `DEFECTO` + cajas `[x, y, w, h]` sobre el defecto | `OK` / `DEFECTO` + cajas + etiqueta por clase |
| **Utilidad en planta** | Baja: el operador debe buscar el defecto manualmente | **Alta**: señala la zona exacta (cuello, hoja, borde) para retrabajo o descarte | Máxima, pero exige alta precisión por subtipo |
| **Requisito de datos** | Cientos de fotos `OK` | Cientos de fotos `OK` / calibración morfológica sin requerir taxonomía cerrada por caja | Miles de instancias etiquetadas manualmente con `bbox + clase` por defecto [3], [4] |
| **Viabilidad con los datos actuales (575 fotos de PC12 sin etiquetas)** | Alta | **Óptima y honesta**: localiza anomalías reales sin inventar clasificaciones frágiles | Baja en fase demo: riesgo de sobreajuste o etiquetas arbitrarias |

**Justificación respecto a los defectos de PC12:** En la estación de Inyectado, los defectos visuales críticos incluyen **mal desbarbado** (rebaba plástica que sobresale en la unión hoja-mango), **mal inyectado**, **pollera tapada** y **óxido en hoja**, además de defectos dimensionales compartidos con PC10 (**desface de cacha**, **largo** y **ancho**). Localizar la caja delimitadora en el cuello o la hoja permite al operador verificar en menos de 1 segundo por qué la pieza fue rechazada, sin esperar a reunir miles de anotaciones multiclase para entrenar un detector supervisado completo (el cual se planifica como transición a Modo `c` en los Meses 4–6).

---

## 2. Arquitectura del Pipeline de Inferencia y Demo Real

### 2.1 Pipeline de Inferencia (`app/detector.py`)

Durante las pruebas exploratorias sobre las **575 imágenes de PC12 (`data_jpg/Inyección`)**, un enfoque puramente basado en PatchCore sin alineación a resolución baja (`256×256` o `384×384` sobre fotos de `4032×3024` tomadas a mano alzada sobre mesas metálicas oxidadas) presentó falsos positivos provocados por las manchas de la mesa y baja sensibilidad a rebabas delgadas de `15–40` px en el borde del mango. Por ello, el servicio de Entrega 2 implementa un pipeline determinista y auditable en **4 etapas** (`cv-collar-anomaly-v1`), complementado por los módulos `app/patchcore.py` (WideResNet-50) y `app/medicion.py` (metrología 2D con OpenCV) heredados del Checkpoint 1:

1. **Preproceso:** Decodificación de imagen binaria, corrección automática de orientación EXIF (`ImageOps.exif_transpose`), conversión a espacio RGB y reescalado proporcional conservando relación de aspecto (lado mayor máximo de `1000` px) para acotar la latencia en CPU por debajo de `550 ms`.
2. **Segmentación (espacios CIE-LAB y HSV):**
   - *Máscara de mango inyectado:* Aislamiento de polímero negro neutro (`L < 95`, `S < 85`), cierre morfológico elíptico (`15×15`) para absorber reflejos especulares sobre el grabado `IMACASA`, apertura (`7×7`) y extracción del contorno principal relleno (`handle_area >= 3%`).
   - *Máscara de hoja metálica adyacente:* Detección de acero neutro brillante (`S < 45`, `L > 130`, `|b - 128| < 14`) conectado espacialmente con la vecindad del mango, generando tanto la silueta real como la silueta rellena.
3. **Detección y localización de anomalías:**
   - *Rebabas / Mal desbarbado en cuello:* Cálculo de la transformada de distancia (`cv2.distanceTransform`) para estimar el semi-ancho del mango (`percentil 85`), aplicación de apertura morfológica adaptativa (`open_r = max(17, int(0.52 * half_width) | 1)`) para obtener el cuerpo suave del mango y sustracción respecto a la silueta real. Se conservan exclusivamente las protuberancias que invaden la zona de borde de la hoja metálica (`solapamiento >= 50%`).
   - *Inclusiones y discontinuidad en cuello:* Diferencia entre la silueta rellena de la hoja y su máscara limpia dentro de la vecindad de la unión hoja-mango.
   - *Óxido en hoja:* Detección cromática dentro de la hoja metálica (`b > 142`, `a > 132`, `S > 45`).
4. **Postproceso y respuesta JSON:** Filtrado de componentes conectados por área mínima y puntaje (`score >= 0.78`), reescalado exacto de cada `bbox = [x, y, w, h]` a la resolución original de entrada (`image_size`), ordenamiento descendente por `score` y serialización al contrato JSON de `POST /predict`.

---

### 2.2 Ejemplos Reales Ejecutando el Servicio en Docker

Las siguientes pruebas fueron ejecutadas directamente con `curl` contra el contenedor Docker (`imacasa-pbl-ia2-api-1`, puerto `8000`) usando las imágenes incluidas en la carpeta `samples/` del repositorio.

#### Caso 1: Pieza Conforme (**OK**) — `samples/machete_ok.jpg`

- **Descripción:** Fotografía cenital de mango negro inyectado (`IMG_5374.HEIC`) con unión hoja-mango limpia y libre de rebabas u óxido.
- **Comando:**
  ```bash
  curl -i -u <API_USER>:<API_PASS> -F "file=@samples/machete_ok.jpg" https://<tu-tunel>/predict
  ```
- **Respuesta JSON real del contenedor Docker (`HTTP 200 OK`):**
  ```json
  {
    "verdict": "OK",
    "confidence": 0.92,
    "mode": "b",
    "detections": [],
    "image_size": [1200, 1600],
    "inference_ms": 514.3
  }
  ```
- **Evidencia visual:** ![Caso OK](figures/fig_caso_ok.jpg)

#### Caso 2: Pieza con Defecto (**DEFECTO**) — `samples/machete_defecto.jpg`

- **Descripción:** Pieza inyectada (`IMG_2872.HEIC`) con rebaba plástica prominente (`mal_desbarbado`) sobresaliendo del cuello superior sobre la hoja de acero.
- **Comando:**
  ```bash
  curl -i -u <API_USER>:<API_PASS> -F "file=@samples/machete_defecto.jpg" https://<tu-tunel>/predict
  ```
- **Respuesta JSON real del contenedor Docker (`HTTP 200 OK`):**
  ```json
  {
    "verdict": "DEFECTO",
    "confidence": 0.91,
    "mode": "b",
    "detections": [
      { "bbox": [416, 152, 90, 66], "score": 0.91 },
      { "bbox": [414, 304, 51, 98], "score": 0.896 }
    ],
    "image_size": [1200, 1600],
    "inference_ms": 421.4
  }
  ```
- **Interpretación:** El detector localiza con exactitud la rebaba principal en el borde de la hoja (`[416, 152, 90, 66]`, `score=0.91`) y la extensión inferior en el collar (`[414, 304, 51, 98]`, `score=0.896`).
- **Evidencia visual:** ![Caso DEFECTO](figures/fig_caso_defecto.jpg)

#### Caso 3: Fallos Honestos del Demo — `samples/machete_fallo_color.jpg` y `samples/machete_fallo_oclusion.jpg`

Para documentar con honestidad las limitaciones del prototipo actual sin iluminación controlada ni cabina física, se evaluaron dos escenarios reales donde el sistema falla:

1. **Fallo por cambio de dominio cromático (`samples/machete_fallo_color.jpg`, `IMG_5418.HEIC`):**
   - **Respuesta JSON real del contenedor Docker (`HTTP 200 OK`):**
     ```json
     {
       "verdict": "OK",
       "confidence": 0.51,
       "mode": "b",
       "detections": [],
       "image_size": [1200, 1600],
       "inference_ms": 63.7
     }
     ```
   - **Por qué falla:** La pieza corresponde a un mango rojo con remaches (fuera del perfil de polímero negro inyectado para el que se calibró `L < 95, S < 85`). El segmentador no encuentra una masa oscura válida y retorna al valor de respaldo (`OK`, `confidence: 0.51`). En producción, este `0.51` cae en la banda de **baja confianza** (`0.50–0.78`) y dispara revisión manual obligatoria; además se resuelve entrenando un detector multiclase/multisegmento con muestras de todos los SKUs/colores.
   - **Evidencia visual:** ![Fallo por cambio de dominio](figures/fig_caso_fallo_color.jpg)

2. **Fallo por oclusión operativa (`samples/machete_fallo_oclusion.jpg`, `IMG_2828.HEIC`):**
   - **Respuesta JSON real observada (`HTTP 200 OK`):**
     ```json
     {
       "verdict": "OK",
       "confidence": 0.92,
       "mode": "b",
       "detections": [],
       "image_size": [1200, 1600],
       "inference_ms": 358.7
     }
     ```
   - **Por qué falla:** La mano del operador cubre más del 70 % de la superficie del mango durante la toma manual. La porción visible no presenta rebaba en el cuello, generando un veredicto `OK` con alta confianza aparente a pesar de que la pieza no fue inspeccionada íntegramente. **Mitigación directa:** uso obligatorio de cabina fija con cuna/tope y disparo de cámara libre de manos (ver Sección 3).
   - **Evidencia visual:** ![Fallo por oclusión](figures/fig_caso_fallo_oclusion.jpg)

---

## 3. Esquema de Implementación en Planta (Estación PC12)

### 3.1 Enfoque Propuesto: Cabina Fija Semi-Automatizada con Iluminación Controlada

Se selecciona una **cabina opaca fija instalada al final de la celda PC12 (salida de desbarbado/inyección)** en lugar de una aplicación móvil manual, por tres razones operativas: (1) elimina la oclusión por manos del operador observada en `IMG_2828`, (2) estabiliza la distancia focal y perpendicularidad necesarias para la metrología 2D (`mm/px` constante), y (3) bloquea los reflejos cambiantes de luz solar y lámparas de nave industrial sobre la hoja pulida.

- **Quién opera:** El operador de la estación PC12 (inspección 100 % en piezas de arranque de lote o muestreo continuo por ciclo) o inspector de QA en auditoría por lote.
- **Dónde:** Mesa auxiliar ergonómica contigua a la prensa/estación de desbarbado de PC12, a altura de cintura (`90–95 cm`), fuera del área de proyección de rebaba caliente.
- **Cómo se captura:** El operador coloca el machete sobre una **cuna Poka-Yoke con tope mecánico** (dos ranuras intercambiables según modelo de hoja) y regla de escala patrón impresa. Un sensor inductivo/óptico de presencia (o pedal libre de manos) dispara la captura en la **cámara cenital global shutter** bajo **panel difusor superior + barras de luz rasante lateral** (para acentuar relieve de rebabas y textura de pollera) y **panel retroiluminado inferior** (para silueta limpia en medición de desface, largo y ancho).
- **Cómo se conecta y muestra el veredicto:** La cámara envía el frame por USB3/GigE al **Nodo Edge industrial** local que corre el contenedor Docker (`POST /predict` sobre `localhost:8000` en red aislada de celda). Un **monitor industrial táctil de 15"** junto a la cabina muestra la imagen con las cajas rojas dibujadas (`Modo b`) y un semáforo/baliza LED Verde (`OK`) o Rojo (`DEFECTO`), indicando al operador si la pieza pasa a empaque/almacén o se deposita en la gaveta roja de retrabajo/cuarentena.

### 3.2 Bosquejo de Estación PC12 (Diagrama Propio)

```mermaid
flowchart TB
    OP["Operador / QA PC12<br/>(Coloca pieza y retira según veredicto)"] -->|1. Coloca machete<br/>libre de manos| CUNA
    subgraph CABINA["Cabina Opaca de Inspección PC12 (IP54)"]
        direction TB
        CAM["Cámara Cenital Global Shutter<br/>(Lente C-mount 12-16 mm, perpendicular)"]
        LUZ1["Barra LED Difusa + Luz Rasante<br/>(Resalta rebaba, pollera y óxido)"]
        M["Machete en Zona de Inspección"]
        CUNA["Cuna / Tope Poka-Yoke + Patrón mm/px<br/>+ Panel Retroiluminado (Silueta 2D)"]
        SENS["Sensor de Presencia / Pedal<br/>(Disparo sin oclusión)"]
        LUZ1 -.-> M
        CAM ---|Captura cenital| M
        M --- CUNA
        SENS -->|Trigger captura| CAM
    end

    CAM -->|2. Frame RGB USB3/GigE| EDGE["Nodo Edge PC12<br/>Docker: FastAPI POST /predict<br/>+ OpenCV Metrología /api/medir"]
    EDGE -->|3. Veredicto JSON + BBoxes| MON["Monitor Táctil 15&quot; + Baliza LED<br/>VERDE: OK | ROJO: DEFECTO + Cajas"]
    MON -->|4a. Pieza OK| PASA["Bandeja Conforme / Siguiente Proceso"]
    MON -->|4b. Pieza DEFECTO| REJ["Gaveta Roja Retrabajo / Cuarentena QA"]
```

---

## 4. Arquitectura Integrada de las 3 Estaciones (PC08, PC10 y PC12)

Aunque el alcance del demo se centra en **PC12 (Inyectado)**, el sistema fue diseñado desde el inicio con una arquitectura modular desacoplada capaz de integrar las tres estaciones documentadas en el repositorio y en los datos levantados en planta:

- **PC08 — Enderezado (`200` imágenes capturadas):** Inspección geométrica de curvatura/torsión de hoja y defectos superficiales previos al montaje/inyección.
- **PC10 — Montaje (`138` imágenes capturadas):** Inspección de remachado/ensamble de cachas y cálculo dimensional compartido de **`desface_cacha`**, **`largo_mm`** y **`ancho_max_mm`** mediante `app/medicion.py`.
- **PC12 — Inyectado (`575` imágenes capturadas):** Inspección visual de defectos de moldeo (`mal_inyectado`, `pollera_tapada`, `mal_desbarbado`, `oxido_hoja`) en `POST /predict` más verificación metrológica 2D.

### 4.1 Flujo de Integración Multiestación

Cada estación ejecuta su **propio Nodo Edge local con Docker** para garantizar baja latencia (`< 500 ms`) y continuidad operativa aun si se cae el Wi-Fi o la red corporativa (*offline-first*). Todos los nodos implementan exactamente el mismo contrato de API (`/health`, `/info`, `/predict`) y sincronizan sus registros (veredicto, confianza, latencia, versión de modelo y referencias de imagen comprimida) hacia un **Servidor Central de Planta (Backend + Base de Datos + MLOps)** donde el equipo de QA visualiza el tablero consolidado por estación, lote y defecto (`/dashboard`).

```mermaid
flowchart LR
    subgraph LINEA["Piso de Producción IMACASA (Inferencia Edge Offline-First)"]
        direction TB
        E08["Estación PC08: Enderezado<br/>Cámara + Nodo Edge Docker<br/>Contrato /predict (Modo b)"]
        E10["Estación PC10: Montaje<br/>Cámara + Nodo Edge Docker<br/>/predict + Metrología desface_cacha"]
        E12["Estación PC12: Inyectado<br/>Cabina + Nodo Edge Docker<br/>/predict + Metrología 2D"]
    end

    subgraph CENTRAL["Servidor Central de Planta / Red Corporativa LAN"]
        GW["Reverse Proxy + Cola de Sincronización<br/>(HTTPS / Zero-Downtime Routing)"]
        DB[("PostgreSQL Unificado<br/>Tabla insp + mediciones<br/>ID Machete / Estación / Versión")]
        OBJ[("MinIO / Almacenamiento S3 Local<br/>Imágenes + DVC Data Store")]
        MLF["MLflow Tracking & Registry<br/>Modelos PC08 / PC10 / PC12"]
        DASH["Dashboard QA Multiestación (/dashboard)<br/>KPIs, Tasa de Defecto, Auditoría"]
    end

    E08 -->|Sync asíncrono TLS| GW
    E10 -->|Sync asíncrono TLS| GW
    E12 -->|Sync asíncrono TLS| GW
    GW --> DB
    GW --> OBJ
    DB --> DASH
    MLF -->|Despliegue versionado<br/>Champion -> Edge| LINEA
```

---

## 5. Prácticas de MLOps

### 5.1 CI/CD Implementado y Despliegue sin Tumbar el Servicio

El repositorio ya incluye un pipeline real de Integración Continua en [`.github/workflows/ci.yml`](file:///c:/Users/eduno/OneDrive/Escritorio/imacasa-pbl-ia2/.github/workflows/ci.yml) que se dispara automáticamente en cada `push` y `pull_request` sobre `main`/`master`:

1. **Linter estático (`ruff check app tests`):** Verifica estilo, imports no utilizados y sintaxis en Python 3.12.
2. **Pruebas automatizadas (`pytest -v`):** Ejecuta 35 pruebas que validan el contrato estricto de `/health`, `/info`, `/predict` (incluyendo códigos `401` sin credenciales, `400` ante archivos corruptos/vacíos, formato exacto de `bbox` sin `label` en Modo `b` sobre `samples/`) y los endpoints de metrología e historial.
3. **Construcción y prueba de humo Docker:** Construye la imagen desde `Dockerfile`, levanta el contenedor en el runner de CI y verifica `GET /health` y `GET /info` con `curl`.

**Estrategia de despliegue sin caída (*Zero-Downtime Deployment*):**
En el nodo Edge de cada estación (o servidor Docker), las actualizaciones se despliegan mediante esquema **Blue/Green con proxy inverso (Traefik / Nginx / Caddy)**:
1. Se descarga la nueva imagen etiquetada por SHA/versión (ej. `imacasa-pc12-api:v0.3.0`) y se inicia como contenedor **Green** en un puerto interno alterno (`8001`) mientras **Blue** (`8000`) sigue atendiendo peticiones de línea.
2. Un script de despliegue consulta repetidamente `GET http://127.0.0.1:8001/health` y ejecuta una inferencia de validación con `samples/machete_defecto.jpg`.
3. Solo cuando el `HEALTHCHECK` pasa 3 veces consecutivas, el proxy conmuta el tráfico hacia **Green** sin cortar conexiones HTTP activas (*graceful drain* de 15 s sobre Blue). Si ocurre un fallo, el proxy revierte instantáneamente a **Blue**.

### 5.2 Versionado y Reproducibilidad (DVC + MLflow)

Para cumplir con trazabilidad industrial ante auditorías de calidad, cada veredicto emitido debe poder reconstruirse exactamente:

- **Versionado de código:** Hash de commit Git (`git_sha`, etiqueta semántica `APP_VERSION`).
- **Versionado de datos (DVC):** Las carpetas pesadas (`data/`, `data_jpg/`) permanecen excluidas de Git en `.gitignore`. En producción, los datasets curados y particionados se versionan mediante **DVC (Data Version Control)** respaldado en almacenamiento de objetos local (**MinIO** en red de planta), generando punteros ligeros `.dvc` versionados en Git [7].
- **Versionado de modelos (MLflow Model Registry):** Cada entrenamiento registra hiperparámetros, matriz de confusión/F1/F2, artefacto de pesos (`.pt` / `.onnx`), `dvc_data_rev` y `git_sha`.
- **Trazabilidad en inferencia:** Cada fila guardada en la base de datos (`insp`) y el encabezado de `/info` vinculan `model_version` + `dataset_dvc_rev`, permitiendo responder qué modelo y qué cohorte de datos produjeron cualquier veredicto histórico.

### 5.3 Política Obligatoria de Reentrenamiento

```mermaid
flowchart TB
    PROD["Producción Edge (/predict)<br/>Registra conf, veredicto, latencia"] --> MON["Monitoreo Continuo<br/>(Tasa defecto, PSI, baja conf)"]
    MON -->|Banda gris 0.50-0.78<br/>o muestreo 5%| HITL["Revisión Humana QA (Human-in-the-Loop)<br/>Confirma / Corrige etiqueta y BBox"]
    MON -->|"Disparador:<br/>Calendario (30d) / N>=200 imgs / Drift"| PREP["Preparación Dataset en DVC<br/>Split ESTRICTO por ID de Machete Físico"]
    HITL --> PREP
    PREP --> TRAIN["Reentrenamiento + Registro MLflow<br/>(Modelo Challenger)"]
    TRAIN --> GATE{"Compuerta Champion / Challenger<br/>Golden Test Set Fijo:<br/>Recall>=98% y FPR<=2%?"}
    GATE -->|No supera umbral| REJ["Rechazar Challenger<br/>Mantener Champion actual"]
    GATE -->|Supera umbral| BG["Despliegue Blue/Green + Canary 48h"]
    BG --> CHECK{"Degradación en vivo<br/>o /health falla?"}
    CHECK -->|Sí| RB["Rollback automático a alias Champion previo"]
    CHECK -->|No| PROM["Promover a Champion oficial"]
```

1. **Disparadores de reentrenamiento (híbrido):**
   - *Por volumen:* Acumulación de $N \ge 200$ imágenes nuevas verificadas y corregidas por QA desde la última versión.
   - *Por drift:* Caída de la confianza media semanal en $\ge 5$ puntos porcentuales, incremento $> 10\%$ en piezas enviadas a banda gris de revisión manual, o Population Stability Index ($\text{PSI} > 0.25$) en histogramas de luminancia/color de entrada (ej. llegada de un lote con mango de color distinto o cambio de proveedor de resina).
   - *Por calendario:* Ciclo preventivo trimestral ante desgaste de moldes o ajustes en iluminación/óptica.
2. **Human-in-the-Loop sin fuga de datos (*Data Leakage*):**
   - Las piezas cuya confianza cae en la zona de incertidumbre ($0.50 \le \text{conf} < 0.78$) más un muestreo aleatorio del 5 % de piezas `OK` se enrutan a la cola de confirmación del inspector QA.
   - Toda nueva captura se agrupa por **identificador único de pieza física (`machete_id` + `lote` + `molde`)** antes de asignarse a `train`, `val` o `test`. **Nunca** se dividen fotografías individuales del mismo machete entre entrenamiento y evaluación, evitando que vistas casi idénticas inflen falsamente las métricas de validación (regla explícita ya advertida en `app/train.py`).
3. **Compuerta de aceptación Champion/Challenger y Rollback:**
   - Se mantiene un **Golden Test Set fijo e inmutable** (revisado por ingeniería de calidad de IMACASA, cubriendo piezas OK y los 4 tipos de defecto de PC12).
   - El modelo *Challenger* solo sustituye al *Champion* si cumple simultáneamente: (a) **Recall en defectos críticos $\ge 98\%$** (priorizando no dejar pasar piezas defectuosas, métrica $F_2$), (b) **tasa de falsos rechazos $\le 2\%$** para no frenar la línea, y (c) latencia dentro del presupuesto de ciclo ($\le 500\text{ ms}$).
   - **Rollback:** El registro de MLflow mantiene el alias `previous-champion` junto a la imagen Docker anterior en el registro local; si durante las primeras 48 horas la tasa de falsos positivos o errores HTTP supera el umbral, un comando `docker compose` / cambio de alias revierte en `< 30 s` al contenedor anterior.
4. **Monitoreo en producción:**
   - Registro por pieza de `verdict`, `confidence`, `inference_ms`, conteo de `detections`, `machete_id`, `estacion` y `model_version`.
   - Alertas automáticas si: (a) la tasa de defectos excede $\mu + 3\sigma$ de la línea base histórica (alerta de proceso en prensa/desbarbado o fallo de cámara), (b) el porcentaje de piezas en banda de baja confianza supera el 8 %, o (c) `inference_ms` p95 supera `800 ms`.

---

## 6. Plan de Desarrollo a 6 Meses (Ejecutable por IMACASA)

### 6.1 Hoja de Ruta Mes a Mes y Transición Demo $\to$ Piloto $\to$ Producción

| Mes | Fase | Objetivos Técnicos y Operativos | Entregables Clave |
| :--- | :--- | :--- | :--- |
| **Mes 1** | **Preparación y Metrología** | Confirmar tolerancias dimensionales formales con Ingeniería IMACASA (`largo_nom`, `ancho_nom`, `desface_max`). Diseñar y fabricar la cabina opaca IP54 + cuna Poka-Yoke para PC12. | Plano mecánico de cabina, tablero patrón de calibración `mm/px`, especificación de tolerancias firmada. |
| **Mes 2** | **Adquisición de Datos y Hardware** | Instalar cámara global shutter, luz rasante y retroiluminación en estación piloto. Capturar protocolo estandarizado de piezas reales OK y con defecto por lote/molde y variantes de color de mango. | Hardware instalado en estación piloto PC12; primer lote curado y versionado en DVC (`>= 600` piezas físicas). |
| **Mes 3** | **Entrenamiento y Refinamiento CV** | Etiquetar cajas y clases en CVAT/Label Studio con QA. Entrenar modelo supervisado ligero (**YOLOv8s / RT-DETR**) para evolucionar de Modo `(b)` a **Modo `(c)`** (multiclase: `mal_inyectado`, `pollera_tapada`, `mal_desbarbado`, `oxido_hoja`) + PatchCore para anomalías inéditas. | Modelo Challenger registrado en MLflow superando Golden Test Set; actualización de `/predict` con soporte Modo `(c)`. |
| **Mes 4** | **Piloto en Sombra (*Shadow Mode*)** | Desplegar contenedor Docker en Nodo Edge en PC12 corriendo en paralelo al inspector humano sin detener la línea. Calibrar umbrales de confianza, banda de revisión manual y tiempos de ciclo. | Reporte de concordancia IA vs. QA (`>= 95%` acuerdo), métricas de latencia real y ajuste ergonómico de cabina. |
| **Mes 5** | **Piloto Asistido e Integración PC10/PC08** | Activar veredicto visual en monitor + baliza para operador en PC12 con revisión QA en banda gris. Replicar módulo de captura y metrología `desface_cacha` en **PC10 (Montaje)** y pruebas iniciales en **PC08 (Enderezado)**. | Dashboard unificado PostgreSQL activo para las 3 estaciones; flujo Human-in-the-Loop operando semanalmente. |
| **Mes 6** | **Producción Completa y Traspaso** | Endurecer despliegue Blue/Green, alertas de drift/PSI, respaldos DVC/MinIO y capacitación formal a operadores y personal de mantenimiento/TI de IMACASA. | Sistema en producción 24/7 en PC12, SOP de operación y mantenimiento, primer ciclo de reentrenamiento auditado. |

### 6.2 Hardware Recomendado (Rangos de Referencia)

| Componente | Especificación Recomendada | Rango de Costo Ref. (USD) | Justificación Técnica |
| :--- | :--- | :---: | :--- |
| **Cámara Industrial** | Sensor CMOS **Global Shutter** 5 MP (2448×2048), interfaz USB3 Vision o GigE PoE + lente C-mount 12–16 mm con filtro polarizador | \$350 – \$700 | Evita deformación *rolling shutter* si la pieza vibra o se mueve; el polarizador reduce reflejos especulares en acero pulido. |
| **Iluminación** | 2 barras LED blancas 5000K en **luz rasante** (15°–30°) + difusor cenital + panel LED plano retroiluminado (para silueta 2D) | \$150 – \$350 | La luz rasante genera sombra en rebabas y pollera tapada; la retroiluminación garantiza umbral Otsu perfecto en `medicion.py`. |
| **Cómputo Edge** | **NVIDIA Jetson Orin Nano (8 GB)** o Mini-PC industrial fanless (Intel Core i5 / 16 GB RAM / SSD NVMe 512 GB, IP40+) | \$450 – \$900 | Ejecuta YOLOv8/PatchCore en `< 50 ms` con TensorRT/ONNX sin depender de Internet ni GPUs de nube. |
| **Cabina y Mecánica** | Estructura cerrada aluminio/acrílico opaco mate (aprox. 80×50×60 cm), cuna de nylon/delrin con tope y sensor óptico de disparo | \$200 – \$450 | Bloquea luz ambiental, protege contra polvo/viruta y asegura distancia fija cámara-pieza. |
| **Interfaz Operador** | Monitor táctil industrial 15"–17" + torre baliza LED (verde/rojo) + botón/pedal de confirmación | \$200 – \$400 | Retroalimentación inmediata sin quitar guantes de seguridad; ergonomía en línea. |
| **Total Estimado (1 Estación)** | **Inversión completa llave en mano por celda** | **\$1,350 – \$2,800** | Escalable a PC10 y PC08 replicando el kit estándar. |

### 6.3 Requerimientos Necesarios de Parte de IMACASA

1. **Validación formal de tolerancias dimensionales:** Definición escrita de valores nominales y tolerancias ($\pm\text{ mm}$) para largo de hoja, ancho máximo y desface de cacha por código/modelo de machete.
2. **Acceso controlado a línea y muestrario físico:** Acceso de captura en celda PC12 durante cambios de molde/turno y préstamo temporal de ~30–50 piezas físicas etiquetadas por QA (OK y rechazos reales históricos).
3. **Infraestructura básica en celda:** Toma eléctrica regulada 110 V (con respaldo UPS básico), punto de red Ethernet LAN hacia el servidor local de planta y espacio físico de ~1 m² junto a la mesa de PC12.
4. **Disponibilidad de QA (2–3 h/semana durante Meses 2–4):** Validación de criterios límite (qué magnitud mínima de rebaba o mancha de óxido se considera rechazo real vs. aceptable).

### 6.4 Riesgos Técnicos, Operativos y Mitigaciones

| Riesgo | Impacto | Probabilidad | Mitigación Propuesta |
| :--- | :---: | :---: | :--- |
| **Reflejos especulares en hoja pulida y cambios de luz ambiental** | Alto | Alta | Cabina opaca cerrada + luz difusa/rasante + filtro polarizador lineal en lente y fuentes LED. |
| **Nuevos colores/modelos de cacha (ej. rojo vs. negro)** | Medio | Alta | Incluir en el dataset de entrenamiento al menos 20% de muestras por SKU/color y enrutar confianza `< 0.78` a QA. |
| **Falsos negativos en defectos críticos de seguridad** | Alto | Media | Optimizar umbral hacia alto *Recall* ($F_2$), combinar detección supervisada con detector de anomalías PatchCore y validar en Golden Set. |
| **Fuga de datos (*Data Leakage*) al dividir fotos del mismo machete** | Alto | Media | Política estricta de particionado por `machete_id` y lote físico en scripts de DVC/entrenamiento. |
| **Polvo, grasa o vibración en planta sobre lente** | Medio | Alta | Carcasa protectora con vidrio óptico fácil de limpiar en inspección de inicio de turno y verificación automática de nitidez/brillo en preproceso. |
| **Caída de red corporativa o actualización defectuosa** | Alto | Baja | Arquitectura Edge *offline-first* (cola SQLite local) + despliegue Blue/Green con rollback automático `< 30 s`. |

---

## 7. Estimación de Datos para Producción (Estación PC12)

De acuerdo con la literatura de visión industrial, los enfoques de **detección de anomalías no supervisada** (referencia **MVTec AD** [1], [2]) requieren del orden de **200 a 400 imágenes `OK` por categoría** bajo iluminación controlada para modelar la variabilidad normal sin defectos. En contraste, los detectores **supervisados con localización multiclase** (ej. familia YOLO / Faster R-CNN sobre defectos superficiales industriales [3], [4], [5]) exigen del orden de **500 a 2,000+ instancias anotadas por clase** dependiendo del tamaño relativo del defecto y su variabilidad morfológica.

### 7.1 Regla de Split y Conversión a Machetes Físicos

- **Regla anti-fuga (por máquina física, no por foto):** El split (`70% Train / 15% Val / 15% Test`) se realiza **estrictamente por máquina física / celda de inyección (y por ID de machete físico), nunca por fotografía individual**. Esto garantiza que el modelo generalice entre distintas máquinas inyectoras, moldes y lotes reales de planta, evitando que múltiples tomas del mismo machete o de la misma prensa contaminen los conjuntos de validación y prueba.
- **Factor de captura:** En una cabina cenital de dos caras o múltiples ángulos (vista superior, vista inferior y vista oblicua/cuello), cada machete físico aporta en promedio **4 fotografías útiles** (2 caras principales + 2 tomas de detalle de cuello/pollera). Por lo tanto:
  $$\text{Machetes físicos} = \left\lceil \frac{\text{Imágenes requeridas}}{4\text{ fotos/machete}} \right\rceil$$

### 7.2 Tabla de Estimación Argumentada por Defecto de PC12

| Defecto (PC12) | Imágenes OK | Imágenes Con Defecto | Split (por máquina física) | Machetes físicos a capturar (OK + Defecto) | Argumento Basado en Literatura y Morfología |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Mal inyectado** (inyección incompleta, huecos o deformación de cacha) | 400 | 450 | 70 / 15 / 15 | **100 OK + 113 c/defecto = 213 machetes** | Defecto de escala media-grande con múltiples geometrías de llenado incompleto y variantes de molde/color; requiere ~450 vistas defectuosas junto a base MVTec AD de ~400 OK [1], [3]. |
| **Pollera tapada** (obstrucción parcial o total del collar/orificio) | 350 | 400 | 70 / 15 / 15 | **88 OK + 100 c/defecto = 188 machetes** | Defecto localizado en geometría repetitiva del collar; menor variabilidad espacial que el óxido, pero sensible al ángulo de iluminación rasante [1], [4]. |
| **Mal desbarbado** (rebaba fina en unión hoja-mango y bordes) | 450 | 650 | 70 / 15 / 15 | **113 OK + 163 c/defecto = 276 machetes** | **Peor caso geométrico:** defecto delgado y pequeño respecto al fotograma (`< 1-3%` del área); la literatura de detección de objetos pequeños exige mayor densidad de ejemplos positivos (~650+) y alta resolución [3], [5]. |
| **Óxido en hoja** (corrosión superficial variable en tono y textura) | 400 | 550 | 70 / 15 / 15 | **100 OK + 138 c/defecto = 238 machetes** | Alta variabilidad de forma, extensión y coloración (naranja a marrón oscuro) frente a reflejos del acero; requiere amplia diversidad de iluminación y casos negativos limpios [1], [5]. |
| **Desface de cacha / Largo / Ancho** *(metrología 2D compartida PC10–PC12)* | 200 | 150 | 70 / 15 / 15 | **50 OK + 38 c/defecto = 88 machetes** | Al resolverse por **segmentación geométrica OpenCV (`medicion.py`)** bajo retroiluminación controlada y calibración `mm/px`, no requiere miles de muestras sino validación estadística (Gage R&R) con ~88 piezas dentro y fuera de tolerancia [6]. |

> **Nota de optimización de captura en planta:** Dado que una misma pieza física `OK` sirve simultáneamente como muestra negativa sana para los cuatro defectos visuales de PC12, el conjunto base de **115 machetes `OK` distintos** (aportando ~460 imágenes limpias multi-vista) cubre la línea base sana de toda la estación. Sumando las piezas con defectos específicos (frecuentemente recuperables de la gaveta histórica de rechazos de QA), IMACASA necesita capturar aproximadamente **660–700 machetes físicos reales** (~2,650–2,800 fotografías bajo protocolo de cabina) para llevar PC12 a producción robusta.

---

## 8. Referencias (Formato IEEE)

[1] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger, "MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Long Beach, CA, USA, 2019, pp. 9592–9600.

[2] P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, and C. Steger, "The MVTec Anomaly Detection Dataset: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," *Int. J. Comput. Vis.*, vol. 129, no. 4, pp. 1038–1059, Apr. 2021.

[3] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, and P. Gehler, "Towards Total Recall in Industrial Anomaly Detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, New Orleans, LA, USA, 2022, pp. 14318–14328.

[4] T.-Y. Lin *et al.*, "Microsoft COCO: Common Objects in Context," in *Computer Vision – ECCV 2014*, Cham, Switzerland: Springer, 2014, pp. 740–755.

[5] X. Tao, D. Zhang, W. Ma, X. Liu, and D. Xu, "Automatic Metallic Surface Defect Detection and Recognition with Convolutional Neural Networks," *Appl. Sci.*, vol. 8, no. 9, p. 1575, Sep. 2018.

[6] R. Gonzalez and R. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.

[7] D. Kreuzberger, N. Kühl, and S. Hirschl, "Machine Learning Operations (MLOps): Overview, Definition, and Architecture," *IEEE Access*, vol. 11, pp. 31866–31879, 2023.

[8] D. Sculley *et al.*, "Hidden Technical Debt in Machine Learning Systems," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 28, Montreal, Canada, 2015, pp. 2503–2511.

---

## Anexos: Resumen de Artefactos en el Repositorio

- **API de Inferencia y Demo UI:** [app/main.py](../app/main.py), [app/detector.py](../app/detector.py), [app/static/demo.html](../app/static/demo.html)
- **Módulos Complementarios CP1:** [app/patchcore.py](../app/patchcore.py), [app/medicion.py](../app/medicion.py), [app/static/index.html](../app/static/index.html)
- **Contenedorización y CI/CD:** [Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml), [.github/workflows/ci.yml](../.github/workflows/ci.yml)
- **Pruebas Automatizadas (`35/35` aprobadas):** [tests/test_api.py](../tests/test_api.py), [tests/test_app.py](../tests/test_app.py), [tests/test_mock.py](../tests/test_mock.py)
- **Muestras de Validación en Vivo:** [samples/README.md](../samples/README.md)
