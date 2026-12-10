"""Verify repository materials; restore the pool and optionally fetch Base from this repo's Release."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_path(name):
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Material path leaves repository: {name}")
    return path


def check(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or changed material: {path}")


def restore_gzip(entry):
    target = checked_path(entry["output"])
    if target.exists():
        check(target, entry["sha256"])
        return
    temporary = target.with_name(target.name + ".part")
    with gzip.open(checked_path(entry["source"]), "rb") as source, temporary.open("wb") as out:
        shutil.copyfileobj(source, out)
    check(temporary, entry["sha256"])
    temporary.replace(target)


def prepare_base(manifest):
    base = manifest["base"]
    target = checked_path(base["weights"]["output"])
    if not target.exists():
        temporary = target.with_name(target.name + ".part")
        request = urllib.request.Request(base["weights"]["url"], headers={"User-Agent": "fine-tune-LLM-materials"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        check(temporary, base["weights"]["sha256"])
        temporary.replace(target)
    check(target, base["weights"]["sha256"])
    # Keep configs/base.json unchanged: materialize its pinned Hub snapshot locally.
    hf_home = Path(os.environ.get("HF_HOME", str(ROOT / "private/hf-cache"))).expanduser()
    hub_cache = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub"))).expanduser()
    snapshot = hub_cache / "models--Qwen--Qwen2.5-0.5B" / "snapshots" / base["revision"]
    snapshot.mkdir(parents=True, exist_ok=True)
    for relative in [*base["files"], base["weights"]["output"]]:
        source = checked_path(relative)
        destination = snapshot / source.name
        if destination.exists():
            check(destination, digest(source))
        else:
            try:
                os.link(source, destination)
            except OSError:
                shutil.copyfile(source, destination)
    print(f"Verified Base snapshot: {snapshot}")
    print(f"For inference, export HF_HOME={hf_home}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Verify Git materials without restoring or downloading")
    parser.add_argument("--with-base", action="store_true", help="Fetch the pinned weights from this repository's Release")
    args = parser.parse_args()
    if args.verify_only and args.with_base:
        parser.error("--verify-only and --with-base are mutually exclusive")
    manifest = json.loads((ROOT / "artifacts/materials.json").read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        check(checked_path(entry["path"]), entry["sha256"])
    print(f"Verified {len(manifest['files'])} repository material files")
    if args.verify_only:
        return
    for entry in manifest["compressed"]:
        restore_gzip(entry)
    print("Training pool restored and SHA256 verified")
    if args.with_base:
        prepare_base(manifest)


if __name__ == "__main__":
    main()
