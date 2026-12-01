"""Check the published digests of this repository.

``MANIFEST.json`` lists, for every file in the release, its byte length, its
SHA-256 and its Git blob SHA-1.  This program recomputes all three from whatever
is on disk and reports any disagreement, so a reader can confirm that the copy
they downloaded is the copy that was archived.  It needs no GPU, no dataset media
and no third-party package.

    python src/check_release_digests.py            # from the repository root
    python src/check_release_digests.py /path/to/MANIFEST.json

A JSON file that will not parse is reported as well, because the archived
results are read as JSON by every other program here.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_blob_sha1(data: bytes) -> str:
    """The identifier Git stores a file under: SHA-1 of the blob header plus bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check(manifest: Path) -> int:
    root = manifest.parent
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    missing, length_mismatch, digest_mismatch, unparseable, ok = [], [], [], [], 0
    for row in doc["files"]:
        path = root / row["path"]
        if not path.is_file():
            missing.append(row["path"])
            continue
        data = path.read_bytes()
        bad = False
        if len(data) != row["bytes"]:
            length_mismatch.append(f"{row['path']} ({len(data)} vs {row['bytes']})")
            bad = True
        if sha256(data) != row["sha256"]:
            digest_mismatch.append(f"{row['path']} sha256")
            bad = True
        if git_blob_sha1(data) != row["git_blob_sha1"]:
            digest_mismatch.append(f"{row['path']} git blob")
            bad = True
        if path.suffix == ".json":
            try:
                json.loads(data.decode("utf-8"))
            except Exception as exc:                        # noqa: BLE001
                unparseable.append(f"{row['path']}: {exc}")
                bad = True
        ok += not bad

    print(f"manifest lists {doc['file_count']} files, {doc['total_bytes']} bytes")
    print(f"verified: {ok}")
    for label, problems in (("missing", missing), ("length mismatch", length_mismatch),
                            ("digest mismatch", digest_mismatch), ("json parse", unparseable)):
        if problems:
            print(f"{label}: {len(problems)}")
            for item in problems[:10]:
                print(f"  {item}")
        else:
            print(f"{label}: none")
    self_names = {"MANIFEST.json", "MANIFEST.gitblob.sha1", "SOURCE_MANIFEST.json"}
    listed = {row["path"] for row in doc["files"]}
    extra = [p.relative_to(root).as_posix() for p in root.rglob("*")
             if p.is_file() and p.relative_to(root).as_posix() not in listed
             and p.relative_to(root).as_posix() not in self_names]
    print(f"unlisted files: {len(extra)}" + (f" -> {sorted(extra)[:10]}" if extra else ""))
    failed = bool(missing or length_mismatch or digest_mismatch or unparseable)
    print("RESULT: FAIL" if failed else "RESULT: OK")
    return 1 if failed else 0


def main() -> int:
    manifest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("MANIFEST.json")
    if not manifest.is_file():
        print(f"no manifest at {manifest}; run this from the repository root")
        return 2
    return check(manifest)


if __name__ == "__main__":
    sys.exit(main())
