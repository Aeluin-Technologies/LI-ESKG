"""Reproduce the NASA EPIC public measurement fixture from pinned local files."""

import csv
import hashlib
import io
import json
import re
import struct
import sys
from datetime import datetime
from pathlib import Path


def text(value: object, key: str) -> str:
    """Parse one bounded scalar of the published JSON record."""
    if isinstance(value, dict):
        field: object = value.get(key)
        if isinstance(field, str) and 0 < len(field) <= 256:
            return field
    raise ValueError(key)


def frames(source: Path) -> list[tuple[str, str, str, str]]:
    """Return date-ordered image metadata, independently of labels."""
    payload: object = json.loads(source.read_text())
    if not isinstance(payload, list) or len(payload) != 12:
        raise ValueError("unexpected record count")
    result: list[tuple[str, str, str, str]] = []
    for record in payload:
        name = text(record, "image")
        if not re.fullmatch(r"epic_(?:1b|RGB)_20151031[0-9]{6}", name):
            raise ValueError("unexpected capture")
        result.append(
            (
                text(record, "date"),
                name,
                text(record, "identifier"),
                text(record, "caption"),
            )
        )
    return sorted(result)[:4]


def luma(source: Path) -> str:
    """Read an 8×8 top-down system thumbnail grid and derive a luminance vector."""
    data = source.read_bytes()
    if (
        len(data) != 246
        or data[:2] != b"BM"
        or struct.unpack_from("<iiHH", data, 18) != (8, -8, 1, 24)
    ):
        raise ValueError("unexpected thumbnail layout")
    return bytes(
        (29 * b + 150 * g + 77 * r + 128) // 256
        for b, g, r in struct.iter_unpack("<BBB", data[54:])
    ).hex()


def fixture(root: Path) -> str:
    """Emit the audit table without keeping image binaries."""
    output = io.StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    for mode in ("natural", "enhanced"):
        for date, name, key, caption in frames(root / (mode + ".json")):
            seconds = (
                datetime.fromisoformat(date) - datetime(2015, 10, 31)
            ).seconds
            thumbnail = root / (name + ".jpg")
            writer.writerow(
                [
                    mode,
                    key,
                    seconds,
                    caption,
                    luma(root / (name + ".jpg.bmp")),
                    hashlib.sha256(thumbnail.read_bytes()).hexdigest(),
                ]
            )
    return output.getvalue()


if __name__ == "__main__":
    sys.stdout.write(fixture(Path(sys.argv[1])))
