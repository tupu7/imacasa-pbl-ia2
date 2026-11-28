"""Detector visual Modo (b) para estación PC12 (Inyectado) de IMACASA.

Pipeline de inferencia real:
1. Preproceso: normalización EXIF, conversión RGB y reescalado proporcional (máx. 1000 px).
2. Segmentación (LAB/HSV): aislamiento del mango negro inyectado y la hoja metálica.
3. Detección y localización:
   - Apertura morfológica adaptativa (distance transform) para aislar rebabas / mal desbarbado
     que sobresalen del cuello hacia la zona de la hoja.
   - Inclusiones oscuras en la silueta de la hoja cerca de la unión hoja-mango.
   - Anomalías cromáticas de óxido en la hoja metálica (espacio LAB/HSV).
4. Postproceso: filtrado por área y score >= MIN_SCORE, reescalado exacto de bounding boxes
   [x, y, w, h] a la resolución original de entrada.
"""

from __future__ import annotations

import io
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_NAME = "cv-collar-anomaly-v1"
MODE = "b"
MIN_DETECTION_SCORE = 0.78


def _largest_handle_mask(
    L_ch: np.ndarray, S_ch: np.ndarray, img_area: int
) -> tuple[np.ndarray | None, float]:
    """Segmenta la región del mango negro inyectado y devuelve su máscara rellena y área."""
    dark = ((L_ch < 95) & (S_ch < 85)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    dark = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    )

    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0

    cnt = max(contours, key=cv2.contourArea)
    handle_area = float(cv2.contourArea(cnt))
    if handle_area < (img_area * 0.03):
        return None, 0.0

    mask = np.zeros_like(dark)
    cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
    return mask, handle_area


def _adjacent_blade_masks(
    L_ch: np.ndarray,
    b_ch: np.ndarray,
    S_ch: np.ndarray,
    handle_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Segmenta la hoja metálica adyacente al mango y su silueta rellena."""
    blade_cand = (
        (S_ch < 45) & (L_ch > 130) & (np.abs(b_ch.astype(int) - 128) < 14)
    ).astype(np.uint8) * 255
    blade_cand = cv2.morphologyEx(
        blade_cand,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    )
    blade_cand = cv2.morphologyEx(
        blade_cand,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )

    handle_near = cv2.dilate(
        handle_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(blade_cand)
    blade_mask = np.zeros_like(blade_cand)
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] < 800:
            continue
        comp = labels == idx
        if np.any(comp & (handle_near > 0)):
            blade_mask[comp] = 255

    b_contours, _ = cv2.findContours(
        blade_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    blade_filled = np.zeros_like(blade_mask)
    if b_contours:
        cv2.drawContours(blade_filled, b_contours, -1, 255, thickness=cv2.FILLED)
    return blade_mask, blade_filled


def detect_mode_b_from_pil(pil_img: Image.Image) -> dict[str, Any]:
    """Ejecuta el pipeline de detección y localización Modo (b) sobre una imagen PIL."""
    t0 = time.perf_counter()
    im = ImageOps.exif_transpose(pil_img).convert("RGB")
    orig_w, orig_h = im.size
    rgb = np.array(im)

    scale = min(1.0, 1000.0 / max(orig_h, orig_w))
    sw = max(1, int(round(orig_w * scale)))
    sh = max(1, int(round(orig_h * scale)))
    small = (
        cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else rgb
    )

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    L_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    S_ch = hsv[:, :, 1]

    handle_mask, handle_area = _largest_handle_mask(L_ch, S_ch, sw * sh)
    if handle_mask is None:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "verdict": "OK",
            "confidence": 0.51,
            "mode": MODE,
            "detections": [],
            "image_size": [orig_w, orig_h],
            "inference_ms": elapsed_ms,
        }

    blade_mask, blade_filled = _adjacent_blade_masks(L_ch, b_ch, S_ch, handle_mask)

    dist_t = cv2.distanceTransform(handle_mask, cv2.DIST_L2, 5)
    pos_dist = dist_t[dist_t > 0]
    half_width = float(np.percentile(pos_dist, 85)) if pos_dist.size else 20.0
    open_r = max(17, int(half_width * 0.52) | 1)
    smooth_body = cv2.morphologyEx(
        handle_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_r, open_r)),
    )
    smooth_dil = cv2.dilate(
        smooth_body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    protrusions = cv2.subtract(handle_mask, smooth_dil)
    protrusions = cv2.morphologyEx(
        protrusions,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    blade_edge_zone = cv2.dilate(
        blade_filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    )
    blade_holes = cv2.bitwise_and(
        cv2.subtract(blade_filled, blade_mask),
        cv2.dilate(handle_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (90, 90))),
    )
    rust_spots = (
        (blade_filled > 0) & (b_ch > 142) & (a_ch > 132) & (S_ch > 45)
    ).astype(np.uint8) * 255
    rust_spots = cv2.morphologyEx(
        rust_spots,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    collar_protrusions = np.zeros_like(protrusions)
    p_num, p_lbl, p_stats, _ = cv2.connectedComponentsWithStats(protrusions)
    for idx in range(1, p_num):
        area_c = int(p_stats[idx, cv2.CC_STAT_AREA])
        if area_c < 260:
            continue
        comp = p_lbl == idx
        overlap = int(np.sum(comp & (blade_edge_zone > 0)))
        if overlap / max(1, area_c) >= 0.50:
            collar_protrusions[comp] = 255

    combined = cv2.bitwise_or(
        collar_protrusions, cv2.bitwise_or(blade_holes, rust_spots)
    )
    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    )

    contours, _ = cv2.findContours(
        combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    detections: list[dict[str, Any]] = []
    for cnt in contours:
        pa = cv2.contourArea(cnt)
        if pa < 290 or pa > handle_area * 0.12:
            continue
        score = min(0.98, round(0.66 + (pa / 1600.0) * 0.29, 3))
        if score < MIN_DETECTION_SCORE:
            continue
        px, py, pw, ph = cv2.boundingRect(cnt)
        x = max(0, min(orig_w - 1, int(round(px / scale))))
        y = max(0, min(orig_h - 1, int(round(py / scale))))
        w = max(1, min(orig_w - x, int(round(pw / scale))))
        h = max(1, min(orig_h - y, int(round(ph / scale))))
        detections.append({"bbox": [x, y, w, h], "score": float(score)})

    detections.sort(key=lambda d: d["score"], reverse=True)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if detections:
        return {
            "verdict": "DEFECTO",
            "confidence": float(detections[0]["score"]),
            "mode": MODE,
            "detections": detections,
            "image_size": [orig_w, orig_h],
            "inference_ms": elapsed_ms,
        }

    ok_conf = 0.92 if np.any(blade_mask) else 0.78
    return {
        "verdict": "OK",
        "confidence": ok_conf,
        "mode": MODE,
        "detections": [],
        "image_size": [orig_w, orig_h],
        "inference_ms": elapsed_ms,
    }


def detect_mode_b_bytes(raw: bytes) -> dict[str, Any]:
    """Decodifica bytes de imagen y ejecuta detección Modo (b)."""
    with Image.open(io.BytesIO(raw)) as img:
        return detect_mode_b_from_pil(img)
