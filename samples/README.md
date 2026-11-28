# Imágenes de Prueba (`samples/`) — Estación PC12 Inyectado

Imágenes reales capturadas en planta (convertidas y normalizadas a 1200×1600 px manteniendo orientación EXIF) para probar el endpoint `POST /predict` con `curl` y en la demo en vivo.

| Archivo | Origen en dataset | Caso | Resultado esperado (`POST /predict`, Modo `b`) |
| :--- | :--- | :--- | :--- |
| `machete_ok.jpg` | `Inyección/IMG_5374.HEIC` | **Caso OK** (mango negro inyectado limpio, cuello sin rebaba) | `verdict: "OK"`, `detections: []` |
| `machete_ok_2.jpg` | `Inyección/IMG_5396.HEIC` | **Caso OK** (mango negro inyectado limpio, ángulo alterno) | `verdict: "OK"`, `detections: []` |
| `machete_defecto.jpg` | `Inyección/IMG_2872.HEIC` | **Caso DEFECTO** (`mal_desbarbado`: rebaba plástica negra en unión hoja-mango) | `verdict: "DEFECTO"` con bounding boxes sobre la rebaba |
| `machete_defecto_2.jpg` | `Inyección/IMG_2860.HEIC` | **Caso DEFECTO** (`mal_desbarbado`: rebaba prominente en cuello superior) | `verdict: "DEFECTO"` con bounding box sobre la rebaba |
| `machete_fallo_oclusion.jpg` | `Inyección/IMG_2828.HEIC` | **Caso de fallo honesto (Oclusión)** — la mano del operador cubre la zona de inspección | Falso negativo / limitación operativa sin cabina fija |
| `machete_fallo_color.jpg` | `Inyección/IMG_5418.HEIC` | **Caso de fallo honesto (Cambio de dominio)** — mango rojo con remaches fuera del dominio calibrado | Baja confianza (`~0.51`) por cambio de color y modelo de cacha |

## Ejemplo de prueba con `curl`

```bash
curl -i -u "$API_USER:$API_PASS" -F "file=@samples/machete_defecto.jpg" https://<tu-tunel>/predict
```
