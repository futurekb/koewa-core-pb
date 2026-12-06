"""Draw the Koewa app icon and write app/assets/koewa.ico and koewa.png.

A rounded square with a speech bubble holding sound-wave bars.
Run: uv run --no-project --with pillow python tools/make_icon.py
"""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "app" / "assets"
CANVAS = 1024
CORNER = 220
TOP_COLOR = (64, 196, 180)
BOTTOM_COLOR = (44, 92, 170)
BUBBLE_COLOR = (255, 255, 255)
BAR_COLOR = (44, 110, 170)
# Bar heights as fractions of the bubble height (a voice-like envelope)
BAR_HEIGHTS = (0.28, 0.55, 0.8, 0.55, 0.28)
ICO_SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
PNG_SIZE = 256


def gradient(size: int) -> Image.Image:
    """Vertical gradient from TOP_COLOR to BOTTOM_COLOR."""
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        t = y / (size - 1)
        c = tuple(round(a + (b - a) * t) for a, b in zip(TOP_COLOR, BOTTOM_COLOR))
        for x in range(size):
            px[x, y] = c
    return img


def draw_icon() -> Image.Image:
    """Render the icon at CANVAS size with transparency outside the rounded square."""
    mask = Image.new("L", (CANVAS, CANVAS), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, CANVAS - 1, CANVAS - 1), CORNER, fill=255)
    icon = Image.new("RGBA", (CANVAS, CANVAS), (0, 0, 0, 0))
    icon.paste(gradient(CANVAS), (0, 0), mask)

    d = ImageDraw.Draw(icon)
    # Speech bubble body and tail
    left, top, right, bottom = 170, 210, 854, 720
    d.rounded_rectangle((left, top, right, bottom), 150, fill=BUBBLE_COLOR)
    d.polygon([(300, 690), (250, 860), (450, 715)], fill=BUBBLE_COLOR)

    # Sound-wave bars centred in the bubble
    bar_w, gap = 62, 42
    total = len(BAR_HEIGHTS) * bar_w + (len(BAR_HEIGHTS) - 1) * gap
    x = (left + right - total) // 2
    cy = (top + bottom) // 2
    span = bottom - top
    for h in BAR_HEIGHTS:
        half = round(span * h / 2)
        d.rounded_rectangle((x, cy - half, x + bar_w, cy + half), bar_w // 2, fill=BAR_COLOR)
        x += bar_w + gap
    return icon


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    icon = draw_icon()
    icon.save(OUT_DIR / "koewa.ico", sizes=ICO_SIZES)
    icon.resize((PNG_SIZE, PNG_SIZE), Image.LANCZOS).save(OUT_DIR / "koewa.png")
    print(f"wrote {OUT_DIR / 'koewa.ico'} and {OUT_DIR / 'koewa.png'}")


if __name__ == "__main__":
    main()
