"""Compare a stable REC silhouette against locally bundled, licensed fonts."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_ASSETS = Path(__file__).with_name("personal_assets")
_FACES = {
    "archivo": ("ArchivoBlack-Regular.ttf", None),
    "dela": ("DelaGothicOne-Latin.ttf", None),
}


def load(key: str):
    file, weight = _FACES[key]
    f = ImageFont.truetype(str(_ASSETS / file), 96)
    if weight:
        f.set_variation_by_axes([weight])
    return f


def mask_for(font, value):
    box = font.getbbox(value)
    im = Image.new("L", (max(1, box[2]-box[0]), max(1, box[3]-box[1])))
    ImageDraw.Draw(im).text((-box[0], -box[1]), value, font=font, fill=255)
    return np.asarray(im)


def _tight(mask):
    y, x = np.where(mask > 105)
    if len(x) < 15 or x.max()-x.min() < 8 or y.max()-y.min() < 3:
        return None
    return mask[y.min():y.max()+1, x.min():x.max()+1]


def fit_mask(mask):
    ink = _tight(mask)
    if ink is None or not 2.0 <= ink.shape[1] / ink.shape[0] <= 5.5:
        return None, 0.0
    n, h = cv2.connectedComponents((ink >= 120).astype(np.uint8))
    major = sum(np.count_nonzero(h == i) >= 12 for i in range(1, n))
    if not 2 <= major <= 4:  # likely letter groups, not a single white object
        return None, 0.0
    resized = cv2.resize(ink, (100, 30)).astype(np.float32)/255
    scores = {}
    for key in _FACES:
        try:
            trial = _tight(mask_for(load(key), "REC"))
            if trial is None:
                continue
        except (OSError, ValueError):
            continue
        transformed = cv2.resize(trial, (100,30), interpolation=cv2.INTER_AREA).astype(np.float32)/255
        # IoU compares the actual stroke silhouettes rather than the width
        # or weight alone; the measured width is reapplied during rendering.
        scores[key] = float(np.minimum(resized, transformed).sum() /
                            np.maximum(resized, transformed).sum())
    if not scores:
        return None, 0.0
    key = max(scores, key=scores.__getitem__)
    if scores[key] < .54:
        return None, scores[key]
    if scores[key] < scores.get("archivo", 0.0) + .015:
        key = "archivo" if "archivo" in scores else key
    return key, scores[key]


def fit_video(frames, layout):
    """Recover the silhouette in memory solely to rank fonts, never to draw it."""
    _, h, w = frames.shape
    x0 = max(0, round((layout.left - .009) * w))
    x1 = min(w, round((layout.left + layout.left_width + .011)*w))
    y0 = max(0, round((layout.y - .70*layout.height)*h))
    y1 = min(h, round((layout.y + .70*layout.height)*h))
    if x1-x0 < 12 or y1-y0 < 5:
        return None, 0.
    crop = frames[np.linspace(0,len(frames)-1,min(48,len(frames))).astype(int), y0:y1, x0:x1]
    stable = np.quantile(crop, .20, axis=0)
    mask = np.rint(np.clip((stable-175)/52, 0, 1)*255).astype(np.uint8)
    return fit_mask(mask)
