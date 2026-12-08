"""Verify the public release files with Python 3.11 or later."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / "references/checksums.json").read_text(encoding="utf-8"))
    errors = []
    for item in manifest["files"]:
        path = (ROOT / item["path"]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            errors.append(item["path"])
            continue
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if path.stat().st_size != item["bytes"] or actual != item["sha256"]:
            errors.append(item["path"])
    print(json.dumps({"files": len(manifest["files"]), "errors": errors}, ensure_ascii=False))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
