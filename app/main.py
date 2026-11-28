"""Servicio unificado de inferencia visual Modo (b) y dashboard IMACASA PC12.

Expone el contrato de la Entrega 2:
- GET  /health   (sin auth)       -> {"status": "ok"}
- GET  /info     (Basic Auth)     -> metadatos del servicio y modelo
- POST /predict  (Basic Auth)     -> inferencia Modo (b) con bounding boxes
- GET  /         (interfaz demo)  -> UI mínima ejecutiva conectada a /predict
- GET  /dashboard y /api/*        -> dashboard multiestación y metrología OpenCV
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import os
import secrets
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

try:
    from app.detector import MODE, MODEL_NAME, detect_mode_b_bytes
except ImportError:
    from detector import MODE, MODEL_NAME, detect_mode_b_bytes

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("IMACASA_DATA_DIR", str(BASE_DIR / "data")))
(DATA_DIR / "images").mkdir(parents=True, exist_ok=True)

# Credenciales HTTP Basic para /info y /predict
API_USER = os.getenv("API_USER", "equipo12")
API_PASS = os.getenv("API_PASS", "imacasa-pc12-demo")
TEAM_NAME = os.getenv("TEAM", "Equipo PC12 Inyectado")
APP_VERSION = os.getenv("APP_VERSION", "0.2.0")

# Secreto y usuarios para el dashboard heredado (/dashboard y /api/*)
_app_secret = os.getenv("APP_SECRET", "")
if not _app_secret or _app_secret in (
    "cambia-este-secreto",
    "reemplaza-por-un-secreto-aleatorio-de-al-menos-32-caracteres",
):
    _app_secret = secrets.token_urlsafe(32)
SECRET = _app_secret.encode()

_app_users = os.getenv("APP_USERS", f"{API_USER}:{API_PASS}:admin")
USERS = {u: (p, r) for u, p, r in (x.split(":") for x in _app_users.split(",") if x)}

STATIONS = {
    "PC08": ("Enderezado", False),
    "PC10": ("Montaje", False),
    "PC12": ("Inyectado", True),
}
ROIS = {
    "mal_inyectado": "Mal inyectado",
    "pollera_tapada": "Pollera tapada",
    "mal_desbarbado": "Mal desbarbado",
    "oxido_hoja": "Óxido en hoja",
}
DEFECTS = [
    ("desface_cacha", "Desface de cacha", ["PC10", "PC12"]),
    ("dimension_largo", "Largo fuera de especificación", ["PC12"]),
    ("dimension_ancho", "Ancho fuera de especificación", ["PC12"]),
] + [(k, v, ["PC12"]) for k, v in ROIS.items()]

db = sqlite3.connect(str(DATA_DIR / "app.db"), check_same_thread=False)
db.row_factory = sqlite3.Row
db.execute(
    """CREATE TABLE IF NOT EXISTS insp(
        id INTEGER PRIMARY KEY, ts TEXT, station TEXT, machete TEXT,
        verdict TEXT, defect TEXT, confidence REAL, score REAL, modo TEXT, image TEXT
    )"""
)
db.execute(
    """CREATE TABLE IF NOT EXISTS mediciones(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, station TEXT, machete TEXT, mm_px REAL,
        largo_mm REAL, ancho_max_mm REAL, desface_mm REAL, largo_ok INTEGER, ancho_ok INTEGER,
        desface_ok INTEGER, veredicto_global TEXT, tolerancias TEXT, image TEXT
    )"""
)
if not db.execute("SELECT 1 FROM insp").fetchone():
    for i, (st, d, v) in enumerate(
        [
            ("PC10", "desface_cacha", "Defecto"),
            ("PC12", "desface_cacha", "Defecto"),
            ("PC12", None, "OK"),
            ("PC12", "oxido_hoja", "Defecto"),
            ("PC08", "torcido", "Defecto"),
            ("PC10", None, "OK"),
        ]
    ):
        db.execute(
            "INSERT INTO insp(ts,station,machete,verdict,defect,confidence,score,modo) VALUES(?,?,?,?,?,?,?,?)",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                st,
                f"M-{100+i}",
                v,
                d,
                0.9,
                0,
                "demo",
            ),
        )
    db.commit()

app = FastAPI(
    title="IMACASA PC12 · Inspección Visual IA",
    version=APP_VERSION,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
basic_security = HTTPBasic()


def require_basic_auth(creds: HTTPBasicCredentials = Depends(basic_security)) -> str:
    """Valida credenciales HTTP Basic usando comparación en tiempo constante."""
    user_ok = secrets.compare_digest(creds.username.encode(), API_USER.encode())
    pass_ok = secrets.compare_digest(creds.password.encode(), API_PASS.encode())
    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized",
            headers={"WWW-Authenticate": "Basic"},
        )
    return creds.username


# ── Contrato Entrega 2 (/health, /info, /predict, /) ──────────────────────────
@app.get("/health")
def health() -> dict[str, str]:
    """Healthcheck público sin autenticación."""
    return {"status": "ok"}


@app.get("/info", dependencies=[Depends(require_basic_auth)])
def info() -> dict[str, str]:
    """Metadatos del servicio, estación, modo y modelo de inferencia."""
    return {
        "equipo": TEAM_NAME,
        "estacion": "PC12 Inyectado",
        "version": APP_VERSION,
        "modo": MODE,
        "modelo": MODEL_NAME,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.post("/predict", dependencies=[Depends(require_basic_auth)])
async def predict(file: UploadFile = File(...)) -> dict:
    """Recibe una imagen (multipart/form-data, campo `file`) y devuelve el contrato Modo (b)."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="El archivo de imagen está vacío.")
    try:
        result = detect_mode_b_bytes(raw)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400, detail="El archivo enviado no es una imagen válida."
        )

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    verdict_db = "Defecto" if result["verdict"] == "DEFECTO" else "OK"
    db.execute(
        "INSERT INTO insp(ts,station,machete,verdict,defect,confidence,score,modo,image) VALUES(?,?,?,?,?,?,?,?,?)",
        (
            ts,
            "PC12",
            file.filename or "api-upload",
            verdict_db,
            "anomalia_localizada" if verdict_db == "Defecto" else None,
            result["confidence"],
            float(len(result["detections"])),
            f"modo-{MODE}",
            file.filename or "",
        ),
    )
    db.commit()
    return result


@app.get("/")
def demo_ui() -> FileResponse:
    """Interfaz web mínima para demostración en vivo de /predict ante IMACASA."""
    return FileResponse(str(BASE_DIR / "static" / "demo.html"))


@app.get("/dashboard")
def dashboard_ui() -> FileResponse:
    """Dashboard multiestación completo (PC08/PC10/PC12, historial y metrología OpenCV)."""
    return FileResponse(str(BASE_DIR / "static" / "index.html"))


# ── Endpoints heredados del prototipo (/api/*) ────────────────────────────────
_models: dict[str, object] = {}


def detector(roi: str):
    p = DATA_DIR / "models" / f"{roi}.pt"
    if roi not in _models:
        if p.exists():
            try:
                from app.patchcore import PatchCore
            except ImportError:
                from patchcore import PatchCore
            _models[roi] = PatchCore().load(str(p))
        else:
            _models[roi] = None
    return _models[roi]


def infer(roi: str, img: Image.Image, raw: bytes):
    pc = detector(roi)
    if pc is None:
        h = int(hashlib.sha1(raw).hexdigest()[:4], 16) % 100
        return h < 30, 0.6 + (h % 40) / 100, float(h), None, "demo"
    s, amap = pc.score(img)
    conf = 0.5 + 0.5 * np.tanh(2 * abs(s - pc.thr) / pc.thr)
    a = (amap - amap.min()) / (np.ptp(amap) + 1e-9)
    heat = np.zeros((*a.shape, 4), np.uint8)
    heat[..., 0] = 255
    heat[..., 3] = (a * 170).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(heat).save(buf, "PNG")
    return s > pc.thr, float(conf), s, base64.b64encode(buf.getvalue()).decode(), "patchcore"


def token(u: str, r: str) -> str:
    b = base64.urlsafe_b64encode(
        json.dumps({"u": u, "r": r, "exp": time.time() + 8 * 3600}).encode()
    ).decode()
    return b + "." + hmac.new(SECRET, b.encode(), hashlib.sha256).hexdigest()


def user(authorization: str = Header(None)):
    try:
        scheme, credentials = authorization.split(" ", 1)
        if scheme.lower() != "bearer":
            raise ValueError("Unsupported authorization scheme")
        b, sig = credentials.split(".", 1)
        expected = hmac.new(SECRET, b.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            raise ValueError("Invalid signature")
        d = json.loads(base64.urlsafe_b64decode(b.encode()))
        if (
            not isinstance(d, dict)
            or not isinstance(d.get("exp"), (int, float))
            or d["exp"] <= time.time()
        ):
            raise ValueError("Expired or malformed token")
        if not isinstance(d.get("u"), str) or not isinstance(d.get("r"), str):
            raise ValueError("Malformed token claims")
        return d
    except Exception:
        raise HTTPException(
            401,
            "Sesión inválida o vencida. Inicia sesión de nuevo.",
            headers={"WWW-Authenticate": "Bearer"},
        )


class Login(BaseModel):
    usuario: str
    clave: str


@app.post("/api/login")
def login(b: Login):
    u = USERS.get(b.usuario)
    if not u or not hmac.compare_digest(u[0], b.clave):
        raise HTTPException(401, "Usuario o contraseña incorrectos.")
    return {"token": token(b.usuario, u[1]), "rol": u[1]}


@app.get("/api/catalogo")
def catalogo(_=Depends(user)):
    return {
        "estaciones": [
            {"id": k, "nombre": v[0], "implementada": v[1]}
            for k, v in STATIONS.items()
        ],
        "defectos": [
            {"id": a, "nombre": b, "estaciones": c} for a, b, c in DEFECTS
        ],
        "rois": ROIS,
    }


@app.get("/api/resumen")
def resumen(_=Depends(user)):
    return {
        r["station"]: {"total": r["n"], "defectos": r["d"], "ultima": r["u"]}
        for r in db.execute(
            "SELECT station, COUNT(*) n, SUM(verdict='Defecto') d, MAX(ts) u FROM insp GROUP BY station"
        )
    }


@app.post("/api/inspeccionar")
async def inspeccionar(
    imagen: UploadFile = File(...),
    roi: str = Form(...),
    station: str = Form("PC12"),
    machete: str = Form("sin-id"),
    u=Depends(user),
):
    if station != "PC12" or roi not in ROIS:
        raise HTTPException(400, "Solo PC12 y zonas: " + ", ".join(ROIS))
    raw = await imagen.read()
    if not raw:
        raise HTTPException(400, "El archivo de imagen está vacío.")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "El archivo enviado no es una imagen válida.")
    t0 = time.time()
    bad, conf, score, heat, modo = infer(roi, img, raw)
    path = str(DATA_DIR / "images" / f"{int(t0*1000)}.jpg")
    img.save(path)
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    db.execute(
        "INSERT INTO insp(ts,station,machete,verdict,defect,confidence,score,modo,image) VALUES(?,?,?,?,?,?,?,?,?)",
        (
            ts,
            station,
            machete,
            "Defecto" if bad else "OK",
            roi if bad else None,
            conf,
            score,
            modo,
            path,
        ),
    )
    db.commit()
    return {
        "estacion": station,
        "veredicto": "Defecto" if bad else "OK",
        "defecto": ROIS[roi] if bad else None,
        "confianza": round(conf, 3),
        "puntaje": round(score, 3),
        "modo": modo,
        "mapa": heat,
        "latencia_ms": round((time.time() - t0) * 1000),
        "timestamp": ts,
    }


@app.get("/api/historial")
def historial(
    station: str = "",
    defect: str = "",
    desde: str = "",
    hasta: str = "",
    _=Depends(user),
):
    q, a = "SELECT * FROM insp WHERE 1=1", []
    for c, v, op in (
        ("station", station, "="),
        ("defect", defect, "="),
        ("ts", desde, ">="),
        ("ts", hasta and hasta + "~", "<="),
    ):
        if v:
            q += f" AND {c} {op} ?"
            a.append(v)
    return [dict(r) for r in db.execute(q + " ORDER BY id DESC LIMIT 200", a)]


@app.post("/api/medir")
async def medir_ep(
    imagen: UploadFile = File(...),
    mm_px: float = Form(...),
    mango: str = Form("derecha"),
    mango_mm: float = Form(130.0),
    largo_nom: float = Form(None),
    largo_tol: float = Form(None),
    ancho_nom: float = Form(None),
    ancho_tol: float = Form(None),
    desface_max: float = Form(None),
    station: str = Form("PC12"),
    machete: str = Form("sin-id"),
    _=Depends(user),
):
    """Mide largo, ancho y desface. Sin tolerancias (pendientes de IMACASA) devuelve solo las medidas."""
    import cv2

    try:
        from app import medicion
    except ImportError:
        import medicion

    if mm_px <= 0 or mango not in ("derecha", "izquierda"):
        raise HTTPException(400, "mm_px > 0 y mango derecha|izquierda.")
    if station not in ("PC10", "PC12"):
        raise HTTPException(400, "La medición dimensional aplica a PC10 y PC12.")
    raw = await imagen.read()
    if not raw:
        raise HTTPException(400, "El archivo de imagen está vacío.")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "El archivo enviado no es una imagen válida.")
    try:
        med = medicion.medir(img, mm_px, mango, mango_mm)
    except ValueError as e:
        raise HTTPException(422, str(e))
    spec = {
        "largo_mm": (largo_nom, largo_tol)
        if largo_nom is not None and largo_tol is not None
        else None,
        "ancho_max_mm": (ancho_nom, ancho_tol)
        if ancho_nom is not None and ancho_tol is not None
        else None,
        "desface_mm": desface_max,
    }
    tol_result = medicion.veredicto(med, spec)

    if not tol_result:
        veredicto_global = "Medido (sin tolerancias)"
    elif all(tol_result.values()):
        veredicto_global = "OK"
    else:
        veredicto_global = "Defecto"

    t0 = time.time()
    path = str(DATA_DIR / "images" / f"med_{int(t0*1000)}.jpg")
    cv2.imwrite(path, img)

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    largo_val = (
        1
        if tol_result.get("largo_mm") is True
        else (0 if tol_result.get("largo_mm") is False else None)
    )
    ancho_val = (
        1
        if tol_result.get("ancho_max_mm") is True
        else (0 if tol_result.get("ancho_max_mm") is False else None)
    )
    desface_val = (
        1
        if tol_result.get("desface_mm") is True
        else (0 if tol_result.get("desface_mm") is False else None)
    )

    cur = db.execute(
        """INSERT INTO mediciones(ts, station, machete, mm_px, largo_mm, ancho_max_mm, desface_mm,
                                 largo_ok, ancho_ok, desface_ok, veredicto_global, tolerancias, image)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            ts,
            station,
            machete,
            mm_px,
            med["largo_mm"],
            med["ancho_max_mm"],
            med["desface_mm"],
            largo_val,
            ancho_val,
            desface_val,
            veredicto_global,
            json.dumps(spec),
            path,
        ),
    )
    if veredicto_global == "Defecto":
        def_code = (
            "desface_cacha"
            if tol_result.get("desface_mm") is False
            else (
                "dimension_largo"
                if tol_result.get("largo_mm") is False
                else "dimension_ancho"
            )
        )
        db.execute(
            "INSERT INTO insp(ts,station,machete,verdict,defect,confidence,score,modo,image) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                ts,
                station,
                machete,
                "Defecto",
                def_code,
                1.0,
                med["desface_mm"],
                "opencv",
                path,
            ),
        )
    elif veredicto_global == "OK":
        db.execute(
            "INSERT INTO insp(ts,station,machete,verdict,defect,confidence,score,modo,image) VALUES(?,?,?,?,?,?,?,?,?)",
            (ts, station, machete, "OK", None, 1.0, 0, "opencv", path),
        )
    db.commit()

    return {
        "id": cur.lastrowid,
        "estacion": station,
        "machete": machete,
        "medidas": med,
        "dentro_de_tolerancia": tol_result,
        "veredicto_global": veredicto_global,
        "timestamp": ts,
    }


@app.get("/api/mediciones")
def listar_mediciones(station: str = "", _=Depends(user)):
    q = "SELECT * FROM mediciones WHERE 1=1"
    a = []
    if station:
        q += " AND station = ?"
        a.append(station)
    q += " ORDER BY id DESC LIMIT 100"
    return [dict(r) for r in db.execute(q, a)]
