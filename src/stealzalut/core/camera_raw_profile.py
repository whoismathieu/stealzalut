"""Camera Raw / Lightroom profiles (``.xmp``) holding the baked grid as a colour table.

What Camera Raw's « Créer un profil » window writes when it is given a ``.cube``,
written here directly: a ``PresetType="Look"`` profile whose ``crs:RGBTable``
names a ``crs:Table_<digest>`` attribute holding the table.

The table is the DNG SDK's RGB table, serialised as follows (read from profiles
Camera Raw 18.7 made from a ``.cube``, see ``ARCHITECTURE.md`` §5):

* ``uint32`` 1, 1, 3, divisions (little-endian): table kind, version,
  dimensions, points per axis;
* ``divisions³`` samples of three ``uint16``, red index slowest and blue
  fastest, each channel stored as the output minus the identity
  ``round(i · 65535 / (divisions − 1))``, modulo 2¹⁶;
* ``uint32`` primaries, ``uint32`` transfer curve, ``uint32`` gamut handling,
  ``float64`` minimum and maximum of the profile's amount slider.

The digest is the MD5 of those bytes.  They are stored as their length
(``uint32``) followed by a zlib stream, written five characters for every four
bytes in base 85 with Adobe's alphabet, least significant digit first.

Camera Raw keeps 32 points per axis at most and brings a larger ``.cube`` down
to that by tetrahedral interpolation; the table is therefore baked at 32
points directly.
"""

from __future__ import annotations

import hashlib
import os
import struct
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from numpy.typing import NDArray

from stealzalut.core.rgb_spaces import DISPLAY_P3, SRGB, RGBSpace

F64 = NDArray[np.float64]

#: Points per axis of the table (the most Camera Raw keeps).
TABLE_SIZE = 32

#: Base-85 alphabet of the DNG SDK's text encoding of big tables.
ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?`'|()[]{}@%$#"
_VALUE = {c: i for i, c in enumerate(ALPHABET)}

_TABLE_KIND = 1
_TABLE_VERSION = 1
_DIMENSIONS = 3
_GAMUT_CLIP = 0
#: Range of the profile's amount slider (0 to 200 %, Camera Raw's default).
AMOUNT_RANGE = (0.0, 2.0)
#: zlib level Camera Raw uses (its text is reproduced byte for byte).
_ZLIB_LEVEL = 6


@dataclass(frozen=True)
class TableEncoding:
    """How Camera Raw is told to read the table: primaries and transfer curve codes."""

    primaries: int
    curve: int


#: Spaces a profile is offered in, with the codes Camera Raw wrote for them.  Only
#: those two were read from real profiles; Adobe RGB is left out until it is.
PROFILE_SPACES: dict[str, TableEncoding] = {
    SRGB.key: TableEncoding(primaries=0, curve=1),
    DISPLAY_P3.key: TableEncoding(primaries=3, curve=1),
}


def encode_text(data: bytes) -> str:
    """Bytes → Adobe's base-85 text (four bytes → five characters, LSB first)."""
    out: list[str] = []
    whole = len(data) - len(data) % 4
    for i in range(0, whole, 4):
        (x,) = struct.unpack_from("<I", data, i)
        for _ in range(5):
            out.append(ALPHABET[x % 85])
            x //= 85
    rest = data[whole:]
    if rest:
        x = int.from_bytes(rest, "little")
        for _ in range(len(rest) + 1):
            out.append(ALPHABET[x % 85])
            x //= 85
    return "".join(out)


def decode_text(text: str) -> bytes:
    """Adobe's base-85 text → bytes (inverse of :func:`encode_text`)."""
    out = bytearray()
    whole = len(text) - len(text) % 5
    for i in range(0, whole, 5):
        x = 0
        for c in reversed(text[i : i + 5]):
            x = x * 85 + _VALUE[c]
        out += struct.pack("<I", x & 0xFFFFFFFF)
    rest = text[whole:]
    if rest:
        x = 0
        for c in reversed(rest):
            x = x * 85 + _VALUE[c]
        out += x.to_bytes(4, "little")[: len(rest) - 1]
    return bytes(out)


def pack_table(data: bytes) -> str:
    """Table bytes → the text of a ``crs:Table_`` attribute (length, zlib, base 85)."""
    return encode_text(struct.pack("<I", len(data)) + zlib.compress(data, _ZLIB_LEVEL))


def unpack_table(text: str) -> bytes:
    """Text of a ``crs:Table_`` attribute → table bytes."""
    raw = decode_text(text)
    (size,) = struct.unpack_from("<I", raw)
    data = zlib.decompress(raw[4:])
    if len(data) != size:
        raise ValueError(f"table of {len(data)} bytes, header says {size}")
    return data


def _identity(size: int) -> NDArray[np.int64]:
    return np.round(np.arange(size) * 65535 / (size - 1)).astype(np.int64)


def table_bytes(grid: F64, space: RGBSpace) -> bytes:
    """Serialise a baked grid as Camera Raw's RGB table.

    Args:
        grid: Grid ``(TABLE_SIZE³, 3)`` in ``[0, 1]``, ``.cube`` ordering (red
            fastest), encoded in *space*.
        space: Space of the grid; one of :data:`PROFILE_SPACES`.

    Raises:
        ValueError: Wrong grid shape, or a space Camera Raw is not known to take.
    """
    n = TABLE_SIZE
    if grid.shape != (n**3, 3):
        raise ValueError(f"grid {grid.shape}, expected ({n**3}, 3)")
    encoding = PROFILE_SPACES.get(space.key)
    if encoding is None:
        raise ValueError(f"no Camera Raw table encoding known for {space.label}")
    values = np.round(np.clip(grid, 0.0, 1.0) * 65535).astype(np.int64)
    values = values.reshape(n, n, n, 3).transpose(2, 1, 0, 3)  # [b][g][r] → [r][g][b]
    axis = _identity(n)
    nominal = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    deltas = ((values - nominal) % 65536).astype("<u2")
    head = struct.pack("<4I", _TABLE_KIND, _TABLE_VERSION, _DIMENSIONS, n)
    tail = struct.pack("<3I2d", encoding.primaries, encoding.curve, _GAMUT_CLIP, *AMOUNT_RANGE)
    body: bytes = deltas.tobytes()
    return head + body + tail


def table_grid(data: bytes) -> tuple[F64, TableEncoding]:
    """Read table bytes back: grid in ``.cube`` ordering and the space codes."""
    kind, version, dims, n = struct.unpack_from("<4I", data)
    if (kind, version, dims) != (_TABLE_KIND, _TABLE_VERSION, _DIMENSIONS):
        raise ValueError(f"unsupported table: kind {kind}, version {version}, {dims} dimensions")
    count = n**3 * 3
    deltas = np.frombuffer(data, dtype="<u2", count=count, offset=16).astype(np.int64)
    axis = _identity(n)
    nominal = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    values = (deltas.reshape(n, n, n, 3) + nominal) % 65536
    grid = values.transpose(2, 1, 0, 3).reshape(-1, 3) / 65535.0
    primaries, curve, _gamut, _low, _high = struct.unpack_from("<3I2d", data, 16 + count * 2)
    return grid, TableEncoding(primaries=primaries, curve=curve)


def profile_xmp(name: str, grid: F64, space: RGBSpace, profile_id: str | None = None) -> str:
    """The text of a Camera Raw profile holding *grid*, laid out as Camera Raw writes it.

    Args:
        name: Name shown in Lightroom's profile browser.
        grid: See :func:`table_bytes`.
        space: See :func:`table_bytes`.
        profile_id: 32 hexadecimal digits; a new random one when ``None``.
    """
    data = table_bytes(grid, space)
    digest = hashlib.md5(data).hexdigest().upper()
    uid = profile_id or uuid.uuid4().hex.upper()
    title = escape(name, {'"': "&quot;"})
    empty = '    <rdf:Alt>\n     <rdf:li xml:lang="x-default"/>\n    </rdf:Alt>\n'
    blocks = "".join(
        f"   <crs:{tag}>\n{empty}   </crs:{tag}>\n"
        for tag in ("ShortName", "SortName", "Group", "Description")
    )
    return (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Adobe XMP Core 7.0-c000 1.000000, '
        '0000/00/00-00:00:00        ">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '    xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"\n'
        '   crs:PresetType="Look"\n'
        '   crs:Cluster=""\n'
        f'   crs:UUID="{uid}"\n'
        '   crs:SupportsAmount="True"\n'
        '   crs:SupportsColor="True"\n'
        '   crs:SupportsMonochrome="True"\n'
        '   crs:SupportsHighDynamicRange="True"\n'
        '   crs:SupportsNormalDynamicRange="True"\n'
        '   crs:SupportsSceneReferred="True"\n'
        '   crs:SupportsOutputReferred="True"\n'
        '   crs:RequiresRGBTables="False"\n'
        '   crs:ShowInPresets="True"\n'
        '   crs:ShowInQuickActions="False"\n'
        '   crs:CameraModelRestriction=""\n'
        '   crs:Copyright=""\n'
        '   crs:ContactInfo=""\n'
        '   crs:Version="18.7"\n'
        '   crs:ProcessVersion="15.4"\n'
        '   crs:ConvertToGrayscale="False"\n'
        f'   crs:RGBTable="{digest}"\n'
        f'   crs:Table_{digest}="{pack_table(data)}"\n'
        '   crs:HasSettings="True">\n'
        "   <crs:Name>\n"
        "    <rdf:Alt>\n"
        f'     <rdf:li xml:lang="x-default">{title}</rdf:li>\n'
        "    </rdf:Alt>\n"
        "   </crs:Name>\n"
        f"{blocks}"
        "  </rdf:Description>\n"
        " </rdf:RDF>\n"
        "</x:xmpmeta>\n"
    )


def write_profile(path: str | Path, name: str, grid: F64, space: RGBSpace) -> Path:
    """Write a profile to *path* (``.xmp`` appended when missing); returns the path."""
    path = Path(path)
    if path.suffix.lower() != ".xmp":
        path = path.with_suffix(".xmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile_xmp(name, grid, space), encoding="utf-8", newline="\n")
    return path


def camera_raw_settings_dir() -> Path | None:
    """The folder Camera Raw and Lightroom read user profiles from, if it exists."""

    appdata = os.environ.get("APPDATA")
    if not appdata:
        return None
    folder = Path(appdata) / "Adobe" / "CameraRaw" / "Settings"
    return folder if folder.is_dir() else None
