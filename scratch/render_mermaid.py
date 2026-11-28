"""Render Mermaid .mmd files to PNG via mermaid.ink API."""
import base64
import urllib.request
import sys
from pathlib import Path

FIGURES_DIR = Path(__file__).parent.parent / "docs" / "figures"

mmd_files = [
    "diag_cabina_pc12.mmd",
    "diag_arquitectura_3estaciones.mmd",
    "diag_mlops_reentrenamiento.mmd",
]

for mmd_name in mmd_files:
    mmd_path = FIGURES_DIR / mmd_name
    png_path = FIGURES_DIR / mmd_name.replace(".mmd", ".png")

    mmd_text = mmd_path.read_text(encoding="utf-8")
    encoded = base64.urlsafe_b64encode(mmd_text.encode("utf-8")).decode("ascii")
    url = f"https://mermaid.ink/img/{encoded}?type=png&width=1200"

    print(f"Downloading {mmd_name} → {png_path.name}...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        png_path.write_bytes(data)
        print(f"  OK — {len(data)//1024} KB saved to {png_path}")
    except Exception as e:
        print(f"  ERROR: {e}", file=sys.stderr)

print("\nDone.")
