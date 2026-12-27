"""Public benchmark inputs. Use only the historical held-out fold."""

import csv
import sys
from pathlib import Path

from panel import buyers, group


def prepare(archive: Path, destination: Path) -> None:
    data = [row for block in group(buyers(archive), False) for row in block]
    if len(data) != 504:
        raise ValueError("holdout")
    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["first", "last", "locality", "postcode", "width", "gold"])
        for i, row in enumerate(data):
            words = row.name.split()
            fields = (
                words[0] if words else "",
                words[-1] if len(words) > 1 else "",
                row.address[1],
                row.address[2],
            )
            writer.writerow(
                [value or f"#missing-{i}" for value in fields]
                + [len(row.name), row.entity]
            )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
