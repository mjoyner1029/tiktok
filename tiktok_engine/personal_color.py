"""Keep analysis and rendering on the same SDR color space."""

from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
import re

_HDR = {"arib-std-b67", "smpte2084"}
_MATRICES = {"bt2020nc": "2020_ncl", "bt2020c": "2020_cl", "bt709": "709"}
_PRIMARIES = {"bt2020": "2020", "bt709": "709", "smpte432": "smpte432"}
_color_scope: ContextVar[dict[Path, str] | None] = ContextVar("input_color", default=None)
_lut_scope: ContextVar[tuple[Path, dict[Path, str]] | None] = ContextVar("camera_lut", default=None)
SDR_TAGS = (
    "-color_range", "tv", "-colorspace", "bt709",
    "-color_trc", "bt709", "-color_primaries", "bt709",
)


def job_color(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        token = _color_scope.set({})
        try:
            with TemporaryDirectory(prefix="reference-cut-lut-", dir="/tmp") as folder:
                lut_token = _lut_scope.set((Path(folder), {}))
                try:
                    return fn(*args, **kwargs)
                finally:
                    _lut_scope.reset(lut_token)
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
    # Dolby Vision 8.4 uses an HLG-compatible base layer.  Its camera footage
    # can be much brighter than generic HLG fixtures encoded at npl=100.
    # Use a conservative normalization for that explicitly tagged profile;
    # leave ordinary HLG and PQ unchanged.  This is not a camera LUT or an
    # attempt to reconstruct Dolby Vision dynamic metadata.
    dolby_hlg = transfer == "arib-std-b67" and any(
        isinstance(info, dict)
        and str(info.get("dv_profile")) == "8"
        and str(info.get("dv_bl_signal_compatibility_id")) == "4"
        for info in video.get("side_data_list", [])
    )
    nominal_peak = 300 if dolby_hlg else 100
    # Convert to linear light, compress the highlights, then apply the
    # destination transfer function. BT.709 tags alone are not a conversion.
    scope[path.resolve()] = (
        f"zscale=matrixin={matrix}:primariesin={primaries}:transferin={transfer}"
        f":rangein={level}:transfer=linear:npl={nominal_peak},"
        "format=gbrpf32le,tonemap=tonemap=mobius:param=0.3:desat=2:peak=10,"
        "zscale=matrix=709:primaries=709:transfer=709:range=limited:dither=error_diffusion,"
        "format=yuv420p,sidedata=mode=delete"
    )


def normalize(path: Path) -> str:
    lut = _lut_scope.get()
    if lut and path.resolve() in lut[1]:
        return lut[1][path.resolve()]
    scope = _color_scope.get()
    return scope.get(path.resolve(), "") if scope else ""


def pipeline(*filters: str) -> str:
    return ",".join(part for part in filters if part)


def normalized_inputs() -> int:
    return len(_color_scope.get() or {})


def missing_filters(listing: str) -> bool:
    names = set(re.findall(r"^\s*[.A-Z]+\s+(\w+)\s+[AVN|.>]+", listing, flags=re.M))
    return not {"zscale", "tonemap", "sidedata"} <= names

def install_camera_lut(source, footage, references, matrix, input_range):
    """Apply only to explicitly selected footage, never the reference."""
    from .personal_lut import LUTError, canonical_cube
    scope = _lut_scope.get()
    if scope is None:
        raise LUTError("Camera LUT can only be used during a render job.")
    if matrix not in ("bt709", "bt2020") or input_range not in ("tv", "pc"):
        raise LUTError("Select the matrix and range matching your log footage.")
    paths = {Path(p).resolve() for p in footage}
    if paths & {Path(p).resolve() for p in references}:
        raise LUTError("Use separate reference and source files for camera LUT conversion.")
    if paths & set(_color_scope.get() or {}):
        raise LUTError("Do not combine a camera-log LUT with tagged HDR footage.")
    dest = scope[0] / "camera.cube"
    size = canonical_cube(Path(source), dest)
    transform = (
        f"scale=in_color_matrix={matrix}:in_range={input_range}:out_range=pc,"
        f"format=gbrpf32le,lut3d=file={dest}:interp=tetrahedral,"
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    scope[1].update({path: transform for path in paths})
    return size

def camera_lut_applied(path):
    scope = _lut_scope.get()
    return bool(scope and path.resolve() in scope[1])
