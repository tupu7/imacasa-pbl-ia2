"""Pruebas de contrato de la API Entrega 2 (/health, /info, /predict y UI).

Valida:
- GET /health sin autenticación (HTTP 200 y {"status": "ok"}).
- GET /info con HTTP Basic Auth (401 sin/malas credenciales, 200 y metadatos Modo b).
- POST /predict con HTTP Basic Auth sobre imágenes reales de ./samples (OK, DEFECTO y fallo).
- Validaciones de error (archivo vacío, archivo corrupto) y bloqueo de /docs y /openapi.json.
"""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

os.environ["API_USER"] = "testuser"
os.environ["API_PASS"] = "testpass"
os.environ["TEAM"] = "Equipo Test PC12"
os.environ["APP_SECRET"] = "test-secret-con-al-menos-32-caracteres-para-pruebas"
os.environ["APP_USERS"] = "testop:testpass123:operador"
os.environ.setdefault("IMACASA_DATA_DIR", tempfile.mkdtemp(prefix="imacasa_api_test_"))

from app.main import app  # noqa: E402

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
VALID_CREDS = base64.b64encode(b"testuser:testpass").decode()
INVALID_CREDS = base64.b64encode(b"wrong:wrong").decode()


@pytest.fixture
def client() -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.mark.anyio
async def test_health_public_200(client: AsyncClient) -> None:
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_info_requires_basic_auth(client: AsyncClient) -> None:
    r_no_auth = await client.get("/info")
    assert r_no_auth.status_code == 401
    assert "Basic" in r_no_auth.headers.get("www-authenticate", "")

    r_bad_auth = await client.get(
        "/info", headers={"Authorization": f"Basic {INVALID_CREDS}"}
    )
    assert r_bad_auth.status_code == 401


@pytest.mark.anyio
async def test_info_returns_expected_metadata(client: AsyncClient) -> None:
    r = await client.get(
        "/info", headers={"Authorization": f"Basic {VALID_CREDS}"}
    )
    assert r.status_code == 200
    data = r.json()
    for key in ("equipo", "estacion", "version", "modo", "modelo", "timestamp"):
        assert key in data, f"Falta campo obligatorio: {key}"
    assert data["estacion"] == "PC12 Inyectado"
    assert data["modo"] == "b"


@pytest.mark.anyio
async def test_predict_requires_basic_auth(client: AsyncClient) -> None:
    sample = (SAMPLES_DIR / "machete_ok.jpg").read_bytes()
    r = await client.post(
        "/predict", files={"file": ("machete_ok.jpg", sample, "image/jpeg")}
    )
    assert r.status_code == 401


@pytest.mark.anyio
async def test_predict_rejects_empty_and_invalid_files(client: AsyncClient) -> None:
    headers = {"Authorization": f"Basic {VALID_CREDS}"}

    r_empty = await client.post(
        "/predict", headers=headers, files={"file": ("empty.jpg", b"", "image/jpeg")}
    )
    assert r_empty.status_code == 400

    r_bad = await client.post(
        "/predict",
        headers=headers,
        files={"file": ("bad.jpg", b"no-soy-imagen", "image/jpeg")},
    )
    assert r_bad.status_code == 400


def _assert_mode_b_contract(data: dict) -> None:
    assert data["verdict"] in ("OK", "DEFECTO")
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["mode"] == "b"
    assert isinstance(data["detections"], list)
    assert isinstance(data["image_size"], list) and len(data["image_size"]) == 2
    img_w, img_h = data["image_size"]
    assert img_w > 0 and img_h > 0
    assert isinstance(data["inference_ms"], (int, float)) and data["inference_ms"] >= 0

    for det in data["detections"]:
        assert "bbox" in det and "score" in det
        assert "label" not in det, "El modo b no debe incluir 'label' en detections"
        x, y, w, h = det["bbox"]
        assert all(isinstance(v, int) for v in (x, y, w, h))
        assert 0 <= x < img_w and 0 <= y < img_h
        assert w > 0 and h > 0
        assert x + w <= img_w and y + h <= img_h
        assert 0.0 <= det["score"] <= 1.0


@pytest.mark.anyio
async def test_predict_real_ok_sample(client: AsyncClient) -> None:
    sample = (SAMPLES_DIR / "machete_ok.jpg").read_bytes()
    r = await client.post(
        "/predict",
        headers={"Authorization": f"Basic {VALID_CREDS}"},
        files={"file": ("machete_ok.jpg", sample, "image/jpeg")},
    )
    assert r.status_code == 200
    data = r.json()
    _assert_mode_b_contract(data)
    assert data["verdict"] == "OK"
    assert data["detections"] == []


@pytest.mark.anyio
async def test_predict_real_defect_sample(client: AsyncClient) -> None:
    sample = (SAMPLES_DIR / "machete_defecto.jpg").read_bytes()
    r = await client.post(
        "/predict",
        headers={"Authorization": f"Basic {VALID_CREDS}"},
        files={"file": ("machete_defecto.jpg", sample, "image/jpeg")},
    )
    assert r.status_code == 200
    data = r.json()
    _assert_mode_b_contract(data)
    assert data["verdict"] == "DEFECTO"
    assert len(data["detections"]) >= 1


@pytest.mark.anyio
async def test_predict_edge_failure_sample_contract(client: AsyncClient) -> None:
    sample = (SAMPLES_DIR / "machete_fallo_color.jpg").read_bytes()
    r = await client.post(
        "/predict",
        headers={"Authorization": f"Basic {VALID_CREDS}"},
        files={"file": ("machete_fallo_color.jpg", sample, "image/jpeg")},
    )
    assert r.status_code == 200
    _assert_mode_b_contract(r.json())


@pytest.mark.anyio
async def test_demo_ui_and_disabled_docs(client: AsyncClient) -> None:
    r_home = await client.get("/")
    assert r_home.status_code == 200
    assert "IMACASA" in r_home.text

    assert (await client.get("/docs")).status_code == 404
    assert (await client.get("/openapi.json")).status_code == 404
