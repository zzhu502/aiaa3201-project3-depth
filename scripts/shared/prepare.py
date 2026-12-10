"""Check out pinned third-party code or fetch hash-verified public experiment inputs."""
import argparse
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen
from zipfile import ZipFile

from scripts.shared.files import ROOT, read_json, sha256_file


def fetch(path, item, verify):
    if not path.exists() and not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            partial = Path(stream.name)
        try:
            request = Request(item["url"], headers={
                "User-Agent": "AIAA3201-Project3/1.0 (+https://github.com/zzhu502/aiaa3201-project3-depth)"
            })
            with urlopen(request, timeout=90) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out)
            if partial.stat().st_size != item["bytes"] or sha256_file(partial) != item["sha256"]:
                raise ValueError(f"Download differs from manifest: {item['name']}")
            partial.replace(path)
            return
        finally:
            partial.unlink(missing_ok=True)
    if path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
        raise ValueError(f"File differs from manifest: {path}")


def checkout(path, url, commit, verify):
    if not path.exists() and not verify:
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", url, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", commit], check=True)
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise ValueError(f"Expected commit {commit} in {path}, found {head}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("sources", "stereo", "video", "nyu", "unidepth"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    env = ROOT / "environment"
    uni = read_json(env / "unidepth-checkpoint.json")
    inputs = read_json(env / "reproduction-inputs.json")
    if args.group == "sources":
        for item in read_json(env / "upstream-sources.json"):
            checkout(ROOT / item["relative_path"], item["url"], item["commit"], args.verify_only)
        src = uni["source_code"]
        checkout(ROOT / src["local_directory"], src["repository"], src["commit"], args.verify_only)
    elif args.group == "unidepth":
        for item in uni["checkpoint"]["files"]:
            fetch(ROOT / uni["checkpoint"]["local_directory"] / item["name"], item, args.verify_only)
    else:
        prefixes = {"stereo": "data/raw/middlebury/", "nyu": "data/raw/nyuv2/", "video": "third_party/"}
        for item in inputs["downloads"]:
            if not item["path"].startswith(prefixes[args.group]):
                continue
            path = ROOT / item["path"]
            fetch(path, item, args.verify_only)
            if args.group == "stereo":
                # Both pinned archives contribute different files to trainingQ.
                with ZipFile(path) as archive:
                    for member in archive.infolist():
                        if member.is_dir() or not member.filename.startswith("MiddEval3/trainingQ/"):
                            continue
                        if args.verify_only:
                            target = path.parent / member.filename
                            if not target.is_file() or target.read_bytes() != archive.read(member):
                                raise ValueError(f"Missing or modified stereo input: {target}. "
                                                 "Run python -m scripts.shared.prepare stereo.")
                        else:
                            archive.extract(member, path.parent)
        if args.group == "video":
            for item in inputs["videos_in_pinned_checkout"]:
                if sha256_file(ROOT / item["path"]) != item["sha256"]:
                    raise ValueError(f"Video hash mismatch: {item['path']}")
    print(f"Verified {args.group}")


if __name__ == "__main__":
    main()
