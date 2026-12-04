"""Generate multi-size Windows app.ico from the SilentSpeak presentation logo."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = PROJECT_ROOT / "presentation" / "SilentSpeak Sign Language Logo.png"
DEFAULT_DST = PROJECT_ROOT / "silentspeak" / "assets" / "app.ico"
ICON_SIZES = [(16, 16), (32, 32), (48, 48), (256, 256)]


def generate_app_ico(src: Path = DEFAULT_SRC, dst: Path = DEFAULT_DST) -> Path:
    """Create a square transparent multi-size ICO (16, 32, 48, 256) without aspect distortion."""
    if not src.is_file():
        raise FileNotFoundError(f"Logo PNG not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    rgba = Image.open(src).convert("RGBA")
    bbox = rgba.getbbox()
    if bbox is not None:
        rgba = rgba.crop(bbox)

    w, h = rgba.size
    side = int(max(w, h) * 1.06)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba, ((side - w) // 2, (side - h) // 2), rgba)

    base = canvas.resize((256, 256), Image.Resampling.LANCZOS)
    base.save(dst, format="ICO", sizes=ICON_SIZES)
    return dst


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate silentspeak/assets/app.ico.")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    args = parser.parse_args()

    out = generate_app_ico(args.src, args.dst)
    ico = Image.open(out)
    print(f"[OK] Generated {out} ({out.stat().st_size} bytes), sizes={ico.info.get('sizes')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
