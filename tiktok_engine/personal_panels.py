"""Opt-in moving-panel building block for compositing experiments.

Independent moving source frames enter the right side of an unchanged base
shot. This does not infer a template from a reference or add panels to exports.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def _cubic(value: float) -> float:
    t = min(1., max(0., value))
    return t*t*(3.-2.*t)


def _fill(image: np.ndarray, width: int, height: int) -> np.ndarray:
    h,w = image.shape[:2]
    scale = max(width/w, height/h)
    rw,rh = max(width,round(w*scale)), max(height,round(h*scale))
    canvas = cv2.resize(image,(rw,rh),interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR)
    x,y=(rw-width)//2,(rh-height)//2
    return canvas[y:y+height,x:x+width]


def right_panels(
    base: np.ndarray, panels: Sequence[np.ndarray], progress: float,
    *, fraction: float = .37, stagger: float = .09,
) -> np.ndarray:
    """Compose up to three independent picture strips and keep canvas shape.

    Call once per frame with the contemporaneous frame from each source;
    the compositor never copies reference pixels or freezes a source.
    """
    if base.ndim!=3 or base.shape[-1]!=3 or min(base.shape[:2])<12:
        raise ValueError("Expected a three-channel base image at least 12×12.")
    if not 1 <= len(panels) <= 3 or not .20 <= fraction <= .60 or not 0 <= stagger <= .20:
        raise ValueError("Use 1–3 panels, width .20–.60, and stagger .00–.20.")
    h,w=base.shape[:2]
    width=round(w*fraction)
    out=base.copy()
    for i,panel in enumerate(panels):
        if panel.ndim!=3 or panel.shape[-1]!=3 or min(panel.shape[:2])<2:
            raise ValueError("Each panel needs its own valid three-channel source frame.")
        y0=round(i*h/len(panels))
        y1=round((i+1)*h/len(panels))
        ease=_cubic((progress-i*stagger)/.44)
        x=w-round(width*ease)
        if x>=w:
            continue
        texture=_fill(panel,width,y1-y0)
        out[y0:y1,x:w]=texture[:, :w-x]
    return out
