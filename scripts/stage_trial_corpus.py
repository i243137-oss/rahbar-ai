"""Init container for the two release-trial Jobs. Verify and copy the approved snapshot."""

import hashlib
import json
import shutil
from pathlib import Path


def main() -> None:
    manifest = Path("/snapshot/_index.json")
    destination = Path("/corpus")
    existing = destination / "_index.json"
    if existing.exists() and existing.read_bytes() != manifest.read_bytes():
        raise ValueError("This claim already contains a different release corpus")
    for entry in json.loads(manifest.read_text()):
        name = entry["file"]
        if name != Path(name).name:
            raise ValueError(f"Invalid manifest filename {name!r}")
        source = Path("/snapshot") / name
        if not source.is_file():
            source = Path("/approved") / name
        if hashlib.sha256(source.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Source digest mismatch for {name}")
        shutil.copyfile(source, destination / name)
    shutil.copyfile(manifest, existing)
    print(f"Staged {len(json.loads(existing.read_text()))} verified documents", flush=True)


if __name__ == "__main__":
    main()
