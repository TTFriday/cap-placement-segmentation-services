#!/usr/bin/env python3
"""Prepare local official COCO val2017 archives (Python 3.10+, stdlib only).

Place both ZIPs directly in --root and keep them unchanged during preparation.
The script does not download or modify them. It publishes --root/prepared/ in
one rename after validation. Its coco_manifest.json uses paths relative to
prepared/, with val_images and calibration/locked IDs sorted by ID and
timing_ids in fixed iteration order. Reruns check archive hashes, the canonical
manifest, and staged file CRCs without re-extracting. Keep raw data local.
"""

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path
from random import Random

VAL_ZIP = "val2017.zip"
ANN_ZIP = "annotations_trainval2017.zip"
ARCHIVE_SIZES = {VAL_ZIP: 815_585_330, ANN_ZIP: 252_907_541}
ANNOTATION_PATH = "annotations/instances_val2017.json"
ANNOTATION_NAMES = {
    f"annotations/{kind}_{split}2017.json"
    for kind in ("instances", "captions", "person_keypoints")
    for split in ("train", "val")
}
OUTPUT_DIR = "prepared"
MANIFEST_NAME = "coco_manifest.json"
IMAGE_COUNT, CAL_COUNT, TIMING_COUNT = 5_000, 1_000, 512
SEED = 20261126
MIB = 1024 * 1024
CHUNK = MIB
IMAGE_NAME = re.compile(r"val2017/[0-9]{12}\.jpg")
JPEG_SOF = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


class PrepError(Exception):
    pass


def local_stat(path, is_dir=False):
    """Reject links (including Windows junctions) in managed paths."""
    result = path.lstat()
    kind = stat.S_ISDIR if is_dir else stat.S_ISREG
    if not kind(result.st_mode) or (
        getattr(result, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    ):
        raise PrepError(f"Expected a local {'directory' if is_dir else 'file'}: {path}")
    return result


def check_archive_size(path, size):
    expected = ARCHIVE_SIZES[path.name]
    if size != expected:
        raise PrepError(f"{path}: expected {expected} bytes, got {size}")


@contextmanager
def staged_archive(path):
    with path.open("rb") as source:
        size = os.fstat(source.fileno()).st_size
        check_archive_size(path, size)
        sha = hashlib.sha256()
        for data in iter(lambda: source.read(CHUNK), b""):
            sha.update(data)
        try:
            archive = zipfile.ZipFile(source)
        except (zipfile.BadZipFile, ValueError) as exc:
            raise PrepError(f"{path}: {exc}") from exc
        with archive:
            yield archive, {"bytes": size, "sha256": sha.hexdigest()}


def index_archive(archive, images):
    """Accept only known COCO member names and bound uncompressed work."""
    directory = "val2017/" if images else "annotations/"
    members = {}
    total_size = 0
    for info in archive.infolist():
        name = info.orig_filename
        is_dir = name == directory
        if not is_dir and not (
            IMAGE_NAME.fullmatch(name) if images else name in ANNOTATION_NAMES
        ):
            raise PrepError(f"Unexpected ZIP member: {name!r}")
        if name in members:
            raise PrepError(f"Duplicate ZIP member: {name!r}")
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind not in (0, stat.S_IFDIR if is_dir else stat.S_IFREG) or (
            not is_dir and info.external_attr & 0x10
        ):
            raise PrepError(f"Unexpected ZIP member type: {name!r}")
        if info.flag_bits & 1 or info.compress_type not in (
            zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED
        ):
            raise PrepError(f"Encrypted or unsupported ZIP member: {name!r}")
        if is_dir:
            if info.file_size or info.CRC:
                raise PrepError(f"Nonempty ZIP directory entry: {name!r}")
        else:
            limit = 32 * MIB if images else (64 if name == ANNOTATION_PATH else 512) * MIB
            if not 0 < info.file_size <= limit:
                raise PrepError(f"Out-of-bounds ZIP member size: {name!r} ({info.file_size})")
        total_size += info.file_size
        members[name] = info
    if total_size > (2048 if images else 1280) * MIB:
        raise PrepError(f"Uncompressed size exceeds limit for {directory}")
    if images and len(members) - (directory in members) != IMAGE_COUNT:
        raise PrepError(f"Expected exactly {IMAGE_COUNT} val2017 JPEG members")
    if not images and ANNOTATION_PATH not in members:
        raise PrepError(f"Missing ZIP member: {ANNOTATION_PATH}")
    return members


def copy_member(archive, info, destination=None):
    """Drain to EOF for zipfile's CRC check, copying only when requested."""
    size = 0
    try:
        with archive.open(info) as source:
            for data in iter(lambda: source.read(CHUNK), b""):
                size += len(data)
                if size > info.file_size:
                    raise PrepError(f"ZIP member exceeds declared size: {info.filename}")
                if destination is not None:
                    destination.write(data)
    except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError) as exc:
        raise PrepError(f"ZIP member {info.filename}: {exc}") from exc
    if size != info.file_size:
        raise PrepError(f"ZIP member size mismatch: {info.filename}")


@contextmanager
def verified_file(path, info):
    if local_stat(path).st_size != info.file_size:
        raise PrepError(f"Prepared file size differs from ZIP: {path}")
    with path.open("rb") as source:
        crc = 0
        for data in iter(lambda: source.read(CHUNK), b""):
            crc = zlib.crc32(data, crc)
        if crc != info.CRC:
            raise PrepError(f"Prepared file CRC differs from ZIP: {path}")
        source.seek(0)
        yield source


def check_jpeg(source, image, info):
    """Read the JPEG frame header for dimensions; don't decode pixels."""
    if source.read(2) != b"\xff\xd8":
        raise PrepError(f"Missing JPEG SOI: {image['path']}")
    while source.tell() < info.file_size:
        if source.read(1) != b"\xff":
            break
        marker = source.read(1)
        while marker == b"\xff":
            marker = source.read(1)
        if not marker or marker[0] < 0xC0 or 0xD0 <= marker[0] <= 0xDA:
            break
        length = int.from_bytes(source.read(2), "big")
        if length < 2 or source.tell() + length - 2 > info.file_size:
            break
        if marker[0] in JPEG_SOF:
            if length < 11:
                break
            frame = source.read(6)
            if len(frame) != 6 or frame[5] == 0 or length != 8 + 3 * frame[5]:
                break
            height = int.from_bytes(frame[1:3], "big")
            width = int.from_bytes(frame[3:5], "big")
            if (width, height) != (image["width"], image["height"]):
                raise PrepError(
                    f"Dimension mismatch for {image['path']}: JPEG {width}x{height}, "
                    f"metadata {image['width']}x{image['height']}"
                )
            return
        source.seek(length - 2, os.SEEK_CUR)
    raise PrepError(f"Missing or malformed JPEG frame header: {image['path']}")


def image_metadata(source, members):
    try:
        data = json.load(source)
    except (UnicodeError, ValueError) as exc:
        raise PrepError(f"Invalid {ANNOTATION_PATH}: {exc}") from exc
    rows = data.get("images") if isinstance(data, dict) else None
    if not isinstance(rows, list) or len(rows) != IMAGE_COUNT:
        raise PrepError(f"Expected exactly {IMAGE_COUNT} image records in {ANNOTATION_PATH}")
    by_id = {}
    for row in rows:
        image_id = row.get("id") if isinstance(row, dict) else None
        if type(image_id) is not int or not 0 <= image_id < 10**12 or image_id in by_id:
            raise PrepError(f"Invalid or duplicate image ID: {image_id!r}")
        name = f"{image_id:012d}.jpg"
        path = f"val2017/{name}"
        if row.get("file_name") != name or path not in members:
            raise PrepError(f"Image filename/ZIP member mismatch for ID {image_id}: expected {path}")
        width, height = row.get("width"), row.get("height")
        if any(type(dim) is not int or not 1 <= dim <= 65535 for dim in (width, height)):
            raise PrepError(f"Invalid image dimensions for {path}: {width!r} x {height!r}")
        by_id[image_id] = {
            "id": image_id, "file_name": name, "path": path, "width": width, "height": height
        }
    # The metadata and ZIP have the same count and every canonical path matched.
    return [by_id[image_id] for image_id in sorted(by_id)]


def split_ids(ids):
    # Explicit Fisher-Yates; use the seeded random() stream (53-bit draws),
    # rejecting the modulo remainder to keep each bounded draw uniform.
    rng = Random(SEED)

    def shuffle(values):
        for i in range(len(values) - 1, 0, -1):
            n = i + 1
            limit = (1 << 53) - (1 << 53) % n
            while (draw := int(rng.random() * (1 << 53))) >= limit:
                pass
            j = draw % n
            values[i], values[j] = values[j], values[i]

    ordered = sorted(ids)
    shuffle(ordered)
    calibration = sorted(ordered[:CAL_COUNT])
    locked = sorted(ordered[CAL_COUNT:])
    timing = locked.copy()
    shuffle(timing)
    return calibration, locked, timing[:TIMING_COUNT]


def manifest_bytes(images, archives):
    calibration, locked, timing = split_ids(image["id"] for image in images)
    document = {
        "schema_version": 1,
        "seed": SEED,
        "split_algorithm": "python-random53-rejection-fisher-yates-v1",
        "archives": archives,
        "calibration_ids": calibration,
        "locked_ids": locked,
        "timing_ids": timing,
        "val_images": images,
        "annotation_path": ANNOTATION_PATH,
    }
    return (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def build_snapshot(target, val_zip, val_members, ann_zip, ann_members, archives):
    (target / "val2017").mkdir()
    (target / "annotations").mkdir()
    for name, info in ann_members.items():
        if name == ANNOTATION_PATH:
            with (target / name).open("xb") as dest:
                copy_member(ann_zip, info, dest)
        else:
            copy_member(ann_zip, info)  # CRC check; never write unused annotations.
    with (target / ANNOTATION_PATH).open("rb") as source:
        images = image_metadata(source, val_members)
    if "val2017/" in val_members:
        copy_member(val_zip, val_members["val2017/"])
    for image in images:
        path, info = target / image["path"], val_members[image["path"]]
        with path.open("x+b") as dest:
            copy_member(val_zip, info, dest)
            dest.seek(0)
            check_jpeg(dest, image, info)
    with (target / MANIFEST_NAME).open("xb") as dest:
        dest.write(manifest_bytes(images, archives))


def check_entries(directory, expected):
    local_stat(directory, is_dir=True)
    names = {entry.name for entry in directory.iterdir()}
    if names != expected:
        raise PrepError(
            f"Prepared contents differ at {directory}: "
            f"{len(expected - names)} missing, {len(names - expected)} unexpected"
        )


def verify_snapshot(target, val_members, ann_members, archives):
    check_entries(target, {"val2017", "annotations", MANIFEST_NAME})
    check_entries(target / "annotations", {Path(ANNOTATION_PATH).name})
    ann_path = target / ANNOTATION_PATH
    with verified_file(ann_path, ann_members[ANNOTATION_PATH]) as source:
        images = image_metadata(source, val_members)
    expected = manifest_bytes(images, archives)
    path = target / MANIFEST_NAME
    if local_stat(path).st_size != len(expected) or path.read_bytes() != expected:
        raise PrepError(f"Manifest differs from archive hashes, metadata, or fixed split: {path}")
    check_entries(target / "val2017", {image["file_name"] for image in images})
    for image in images:
        path, info = target / image["path"], val_members[image["path"]]
        with verified_file(path, info) as source:
            check_jpeg(source, image, info)
    # Matching archive SHA-256 values carry forward the first run's full ZIP CRC
    # validation; the prepared files were just checked against their ZIP CRCs.


def prepare(root):
    root = root.resolve(strict=True)
    target = root / OUTPUT_DIR
    manifest = target / MANIFEST_NAME
    val_path, ann_path = root / VAL_ZIP, root / ANN_ZIP
    for path in (val_path, ann_path):
        check_archive_size(path, local_stat(path).st_size)
    with staged_archive(val_path) as (val_zip, val_hash), staged_archive(ann_path) as (
        ann_zip, ann_hash
    ):
        val_members = index_archive(val_zip, images=True)
        ann_members = index_archive(ann_zip, images=False)
        archives = {VAL_ZIP: val_hash, ANN_ZIP: ann_hash}
        if os.path.lexists(target):
            verify_snapshot(target, val_members, ann_members, archives)
            return manifest, False
        with tempfile.TemporaryDirectory(prefix=".prepare-coco-", dir=root) as work:
            snapshot = Path(work) / OUTPUT_DIR
            snapshot.mkdir()
            build_snapshot(snapshot, val_zip, val_members, ann_zip, ann_members, archives)
            try:
                snapshot.rename(target)
            except OSError:
                if not os.path.lexists(target):
                    raise
                # Another run finished first. Accept only an identical snapshot.
                verify_snapshot(target, val_members, ann_members, archives)
                return manifest, False
    return manifest, True


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--root", required=True, type=Path, help=f"directory containing {VAL_ZIP} and {ANN_ZIP}"
    )
    args = parser.parse_args()
    try:
        manifest, created = prepare(args.root)
    except (PrepError, OSError) as exc:
        parser.exit(1, f"prepare_coco: {exc}\n")
    print(f"{'Prepared' if created else 'Already verified'}: {manifest}")


if __name__ == "__main__":
    sys.exit(main())
