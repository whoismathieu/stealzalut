"""Tests for stealzalut.core.camera_raw_profile — Camera Raw profiles written directly."""

from __future__ import annotations

import hashlib
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from stealzalut.core.camera_raw_profile import (
    AMOUNT_RANGE,
    TABLE_SIZE,
    decode_text,
    encode_text,
    pack_table,
    profile_xmp,
    table_bytes,
    table_grid,
    unpack_table,
    write_profile,
)
from stealzalut.core.lut_engine import generate_neutral_grid
from stealzalut.core.rgb_spaces import ADOBE_RGB, DISPLAY_P3, SRGB

TABLE_LENGTH = 16 + TABLE_SIZE**3 * 6 + 28


def _grid(seed: int = 0) -> np.ndarray:
    """A grid away from the identity, with values at both ends of [0, 1]."""
    rng = np.random.default_rng(seed)
    neutral = generate_neutral_grid(TABLE_SIZE)
    return np.clip(neutral**1.4 + rng.normal(0, 0.05, neutral.shape), 0.0, 1.0)


class TestText:
    @pytest.mark.parametrize("length", [0, 1, 2, 3, 4, 5, 7, 8, 9, 101])
    def test_round_trip(self, length: int) -> None:
        data = np.random.default_rng(length).integers(0, 256, length, dtype=np.uint8).tobytes()
        text = encode_text(data)
        assert len(text) == length // 4 * 5 + (length % 4 + 1 if length % 4 else 0)
        assert decode_text(text) == data

    def test_least_significant_digit_first(self) -> None:
        assert encode_text(struct.pack("<I", 1)) == "10000"
        assert encode_text(struct.pack("<I", 85)) == "01000"

    def test_text_never_needs_escaping_in_an_attribute(self) -> None:
        text = encode_text(bytes(range(256)) * 4)
        assert not set(text) & set('"<>&')

    def test_pack_round_trip_and_length_header(self) -> None:
        data = b"StealZaLut" * 50
        text = pack_table(data)
        assert struct.unpack_from("<I", decode_text(text))[0] == len(data)
        assert unpack_table(text) == data


class TestTable:
    def test_layout(self) -> None:
        data = table_bytes(_grid(), DISPLAY_P3)
        assert len(data) == TABLE_LENGTH
        assert struct.unpack_from("<4I", data) == (1, 1, 3, TABLE_SIZE)
        primaries, curve, gamut, low, high = struct.unpack_from("<3I2d", data, TABLE_LENGTH - 28)
        assert (primaries, curve, gamut) == (3, 1, 0)
        assert (low, high) == AMOUNT_RANGE

    def test_identity_is_stored_as_zero_deltas(self) -> None:
        data = table_bytes(generate_neutral_grid(TABLE_SIZE), SRGB)
        assert not any(data[16 : TABLE_LENGTH - 28])

    def test_space_codes(self) -> None:
        grid = _grid()
        assert table_grid(table_bytes(grid, SRGB))[1].primaries == 0
        assert table_grid(table_bytes(grid, DISPLAY_P3))[1].primaries == 3

    def test_round_trip_to_16_bits(self) -> None:
        grid = _grid(3)
        back, _ = table_grid(table_bytes(grid, SRGB))
        assert np.abs(back - grid).max() <= 0.5 / 65535 + 1e-12

    def test_red_index_is_slowest(self) -> None:
        """Sample 1 of the table is the cube's blue axis (cube index size²)."""
        grid = generate_neutral_grid(TABLE_SIZE)
        grid[TABLE_SIZE**2] = (0.0, 0.0, 0.0)
        data = table_bytes(grid, SRGB)
        delta = struct.unpack_from("<3H", data, 16 + 6)
        step = round(65535 / (TABLE_SIZE - 1))
        assert delta == (0, 0, 65536 - step)

    def test_rejects_wrong_size_and_unknown_space(self) -> None:
        with pytest.raises(ValueError):
            table_bytes(generate_neutral_grid(17), SRGB)
        with pytest.raises(ValueError):
            table_bytes(_grid(), ADOBE_RGB)


class TestProfile:
    def test_xmp_is_well_formed_and_named(self) -> None:
        text = profile_xmp('Nuit "Tokyo" & co', _grid(), DISPLAY_P3)
        root = ET.fromstring(text)
        names = [el.text for el in root.iter("{http://www.w3.org/1999/02/22-rdf-syntax-ns#}li")]
        assert 'Nuit "Tokyo" & co' in names
        assert 'crs:PresetType="Look"' in text

    def test_digest_names_the_table(self) -> None:
        grid = _grid(1)
        text = profile_xmp("x", grid, SRGB, "0" * 32)
        digest = re.search(r'crs:RGBTable="([0-9A-F]{32})"', text).group(1)  # type: ignore[union-attr]
        assert digest == hashlib.md5(table_bytes(grid, SRGB)).hexdigest().upper()
        packed = re.search(rf'crs:Table_{digest}="([^"]*)"', text).group(1)  # type: ignore[union-attr]
        assert unpack_table(packed) == table_bytes(grid, SRGB)
        assert 'crs:UUID="' + "0" * 32 + '"' in text

    def test_new_profiles_get_new_ids(self) -> None:
        grid = _grid()
        texts = [profile_xmp("x", grid, SRGB) for _ in range(3)]
        ids = {re.findall(r'crs:UUID="(\w+)"', text)[0] for text in texts}
        assert len(ids) == 3

    def test_write_adds_extension(self, tmp_path: Path) -> None:
        path = write_profile(tmp_path / "look", "look", _grid(), SRGB)
        assert path.suffix == ".xmp"
        assert path.read_text(encoding="utf-8").startswith("<x:xmpmeta")
