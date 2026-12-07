"""Keep analysis and rendering on the same SDR color space."""

from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import re

_HDR = {"arib-std-b67", "smpte2084"}
_MATRICES = {"bt2020nc": "2020_ncl", "bt2020c": "2020_cl", "bt709": "709"}
_PRIMARIES = {"bt2020": "2020", "bt709": "709", "smpte432": "smpte432"}
_color_scope: ContextVar[dict[Path, str] | None] = ContextVar("input_color", default=None)
SDR_TAGS = (
    "-color_range", "tv", "-colorspace", "bt709",
    "-color_trc", "bt709", "-color_primaries", "bt709",
)


def job_color(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        token = _color_scope.set({})
        try:
            return fn(*args, **kwargs)
        finally:
            _color_scope.reset(token)
    return run


def remember(path, video):
    scope = _color_scope.get()
    if scope is None:
        return
    transfer = video.get("color_transfer")
    if transfer not in _HDR:
        return
    matrix = _MATRICES.get(video.get("color_space"), "2020_ncl")
    primaries = _PRIMARIES.get(video.get("color_primaries"), "2020")
    level = "full" if video.get("color_range") == "pc" else "limited"
    # Convert to linear light, compress the highlights, then apply the
    # destination transfer function. BT.709 tags alone are not a conversion.
    scope[path.resolve()] = (
        f"zscale=matrixin={matrix}:primariesin={primaries}:transferin={transfer}"
        f":rangein={level}:transfer=linear:npl=100,"
        "format=gbrpf32le,tonemap=tonemap=mobius:param=0.3:desat=2:peak=10,"
        "zscale=matrix=709:primaries=709:transfer=709:range=limited:dither=error_diffusion,"
        "format=yuv420p,sidedata=mode=delete"
    )


def normalize(path: Path) -> str:
    scope = _color_scope.get()
    return scope.get(path.resolve(), "") if scope else ""


def pipeline(*filters: str) -> str:
    return ",".join(part for part in filters if part)


def normalized_inputs() -> int:
    return len(_color_scope.get() or {})


def missing_filters(listing: str) -> bool:
    names = set(re.findall(r"^\s*[.A-Z]+\s+(\w+)\s+[AVN|.>]+", listing, flags=re.M))
    return not {"zscale", "tonemap", "sidedata"} <= names
