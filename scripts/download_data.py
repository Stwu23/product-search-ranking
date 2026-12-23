"""Download the ESCI dataset at a pinned commit and verify each file.

The repository stores the parquet files with Git LFS, so a plain raw URL only
returns a small pointer file. The pointer holds the SHA-256 and size of the
real file; we read it first and use it to verify the download.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "amazon-science/esci-data"
FILES = [
    "shopping_queries_dataset_examples.parquet",
    "shopping_queries_dataset_products.parquet",
]
CHUNK = 1 << 20


def read_pointer(commit: str, name: str) -> tuple[str, int]:
    url = f"https://raw.githubusercontent.com/{REPO}/{commit}/shopping_queries_dataset/{name}"
    text = urllib.request.urlopen(url, timeout=60).read().decode()
    fields = dict(line.split(" ", 1) for line in text.strip().splitlines())
    return fields["oid"].removeprefix("sha256:"), int(fields["size"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def download(commit: str, name: str, out_dir: Path) -> None:
    expected, size = read_pointer(commit, name)
    target = out_dir / name
    if target.exists() and target.stat().st_size == size and sha256(target) == expected:
        print(f"ok (already downloaded)  {name}")
        return

    url = f"https://media.githubusercontent.com/media/{REPO}/{commit}/shopping_queries_dataset/{name}"
    partial = target.with_suffix(".partial")
    print(f"downloading {name} ({size / 1e6:.0f} MB)", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as f:
        while block := response.read(CHUNK):
            f.write(block)

    actual = sha256(partial)
    if actual != expected:
        sys.exit(f"checksum mismatch for {name}: expected {expected}, got {actual}")
    partial.replace(target)
    print(f"ok  {name}  sha256={actual}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True, help="esci-data commit to download")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        download(args.commit, name, args.out)


if __name__ == "__main__":
    main()
