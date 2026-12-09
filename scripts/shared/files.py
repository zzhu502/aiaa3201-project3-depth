"""Common project paths, SHA-256 and atomic publication of a new result directory."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
# In the full research workspace the same release assets live inside its public copy.
ASSET_ROOT = ROOT / "submission/github" if (ROOT / "submission/current.json").is_file() else ROOT


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@contextmanager
def staged_directory(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    with TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        yield stage
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
