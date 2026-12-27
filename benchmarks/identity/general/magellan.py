"""Inspect the fixed CC BY 4.0 Zenodo edition without extracting archive paths."""

import gzip
import hashlib
import json
import re
import tarfile
import tempfile
from http.client import HTTPSConnection

PATH = "/records/8164151/files/magellanExistingDatasets.tar.gz?download=1"
LIMIT = 620_000_000


def inspect() -> None:
    """Download only to the worker scratch area and report metadata."""
    with tempfile.TemporaryFile() as archive:
        connection = HTTPSConnection("zenodo.org", timeout=90)
        digest = hashlib.sha256()
        published = hashlib.md5(usedforsecurity=False)
        try:
            connection.request(
                "GET", PATH, headers={"User-Agent": "LI-ESKG-research/2"}
            )
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError(f"Zenodo HTTP {response.status}")
            while chunk := response.read(1 << 20):
                if archive.tell() + len(chunk) > LIMIT:
                    raise ValueError("archive size limit")
                digest.update(chunk)
                published.update(chunk)
                archive.write(chunk)
        finally:
            connection.close()
        if published.hexdigest() != "5fb0bbec3869a9d9ce12e9ba6f3fe461":
            raise ValueError("unrecognized edition")
        print(json.dumps({"bytes": archive.tell(), "sha256": digest.hexdigest()}))
        archive.seek(0)
        with gzip.GzipFile(fileobj=archive) as stream:
            with tarfile.open(fileobj=stream, mode="r|", stream=True) as files:
                total = 0
                for index, file in enumerate(files):
                    total += file.size
                    if index > 16384 or total > 8 << 30 or file.size < 0:
                        raise ValueError("catalogue size limit")
                    if (
                        file.isfile()
                        and re.fullmatch(r"[a-zA-Z0-9._ ()/-]{1,180}", file.name)
                        and re.search(
                            r"itunes|beer|walmart|dirty|scholar|dblp", file.name, re.I
                        )
                    ):
                        print(json.dumps({"member": file.name, "bytes": file.size}))


if __name__ == "__main__":
    inspect()
