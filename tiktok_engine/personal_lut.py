"""Strict, bounded 3D CUBE import for a user-supplied SDR camera transform."""
from pathlib import Path
import math

MAX_LUT_BYTES = 16 * 1024**2

class LUTError(ValueError):
    pass

def canonical_cube(source: Path, dest: Path) -> int:
    """Validate a pure 3D cube and write only numeric, canonicalized directives."""
    try:
        with source.open("rb") as f:
            data = f.read(MAX_LUT_BYTES + 1)
        if len(data) > MAX_LUT_BYTES:
            raise LUTError("The camera LUT must be under 16 MiB.")
        text = data.decode("utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise LUTError("Choose a readable text-format .cube camera LUT.") from exc
    size = None
    domain = {}
    rows = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        key = parts[0]
        if key == "TITLE":
            if rows:
                raise LUTError("Invalid CUBE header after color table.")
            continue
        if key == "LUT_3D_SIZE":
            if size is not None or rows or len(parts) != 2:
                raise LUTError("Invalid LUT_3D_SIZE.")
            try:
                size = int(parts[1])
            except ValueError as exc:
                raise LUTError("Invalid LUT_3D_SIZE.") from exc
            if not 2 <= size <= 65:
                raise LUTError("Use a 3D LUT with cube size between 2 and 65.")
            continue
        if key in ("DOMAIN_MIN", "DOMAIN_MAX"):
            if key in domain or rows:
                raise LUTError("Invalid CUBE domain header.")
            parts = parts[1:]
        else:
            if size is None or len(rows) >= size**3:
                raise LUTError("Invalid or excessive CUBE color table rows.")
        try:
            values = tuple(map(float, parts))
        except ValueError as exc:
            raise LUTError("Only a plain three-dimensional CUBE LUT is supported.") from exc
        if len(values) != 3 or any(not math.isfinite(x) or abs(x)>16 for x in values):
            raise LUTError("Invalid CUBE numeric row.")
        if key in ("DOMAIN_MIN", "DOMAIN_MAX"):
            domain[key] = values
        else:
            rows.append(values)
    if size is None or len(rows) != size**3:
        raise LUTError("The CUBE table has the wrong number of rows.")
    low, high = domain.get("DOMAIN_MIN", (0,0,0)), domain.get("DOMAIN_MAX", (1,1,1))
    if any(a >= b for a,b in zip(low, high)):
        raise LUTError("Invalid CUBE input domain.")
    def line(values):
        return " ".join(format(v,".10g") for v in values)
    with dest.open("w", encoding="ascii") as out:
        out.write(f"LUT_3D_SIZE {size}\nDOMAIN_MIN {line(low)}\nDOMAIN_MAX {line(high)}\n")
        for values in rows:
            out.write(line(values)+"\n")
    return size
