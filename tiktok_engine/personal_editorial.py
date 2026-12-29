"""Optional editorial title layer. Draw new type from user text, never reference pixels."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

_ASSETS = Path(__file__).with_name("personal_assets")


def _line(draw, text, face, *, width, height, y, fraction, color):
    if not text:
        return
    # Fit both axes using actual glyph bounds. Never squeeze/stretch the typeface.
    low, high = 1, max(1, round(min(width, height) * fraction))
    while low < high:
        size = (low + high + 1) // 2
        font = ImageFont.truetype(str(face), size)
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= width * .88 and box[3] - box[1] <= height * .14:
            low = size
        else:
            high = size - 1
    font = ImageFont.truetype(str(face), low)
    box = draw.textbbox((0, 0), text, font=font)
    x = round((width - (box[2] - box[0])) / 2 - box[0])
    top = round(y * height - (box[3] - box[1]) / 2 - box[1])
    draw.text((x, top), text, font=font, fill=color)


def render_title(path: Path, headline: str, subtitle: str, width: int, height: int,
                 custom_font: Path | None = None) -> None:
    """Large amber display type plus quieter serif copy; transparent elsewhere."""
    canvas = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(canvas)
    _line(draw, headline.upper(), custom_font or _ASSETS / "ArchivoBlack-Regular.ttf",
          width=width, height=height, y=.30, fraction=.16, color=(255, 184, 28, 255))
    _line(draw, subtitle, _ASSETS / "LiberationSerif-Regular.ttf",
          width=width, height=height, y=.69, fraction=.045, color=(255, 210, 105, 255))
    canvas.save(path)
