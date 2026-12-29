"""Consolidated verifier for V2 augmented dataset stages (batch_01..04) and `vn_final`.

Verifies SHA-256 manifests, split boundaries, calibration list integrity, and
small-sign counts without opening held-out test images or labels.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import yaml
from PIL import Image

from build_v2_dataset import OUT_B02, OUT_B03, OUT_B04, V2_DATA_ROOT, parse, rows, sha, stats

LOCK = V2_DATA_ROOT / "locked"
REVIEWED = V2_DATA_ROOT / "vn_reviewed"
REVIEWED_17 = V2_DATA_ROOT / "vn_reviewed_17"
REVIEWED_25 = V2_DATA_ROOT / "vn_reviewed_25"
REVIEWED_59 = V2_DATA_ROOT / "vn_reviewed_59"
REVIEWED_63 = V2_DATA_ROOT / "vn_reviewed_63"
VN_FINAL = Path("data/processed_v2")
WEIGHTS = Path("ckpt/pretrained/yolo26n.pt")

INDEX_SHA = "1884050c030a17746c397b449df1edeb101c357f13339cce5541146eafc6dbdc"
REVIEWED_SHA = "a0c51cc4647a6abaad904cf3f9747a51baa85eff5cb567870f842c99bb868383"
REVIEWED_17_SHA = "cb8119bed73da44ee634aa2313278e9706f873df777e7cebad25f1cf4c6e02d5"
REVIEWED_25_SHA = "f26f7b901f8e0ef5252feb906cf733eb774659ebcd5c2acb8ebaa5949c563904"
REVIEWED_59_SHA = "b637144c404401821fabc66397a2d4193898d8ad9be9745831b2744df89e51fe"
REVIEWED_63_SHA = "55cb83e3da015000d178b8fac3eabc691634c19a34187d071fd83a1dfd9bb820"
VN_FINAL_SHA = "b84bda3b5ae5021ffd3e4b0ca4d2efde9e23ffc9e21bbc96ddb9ece94be0b5b9"
COCO_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


def reviewed_for_index(index_sha256: str) -> Path:
    for digest, root in ((VN_FINAL_SHA, VN_FINAL), (REVIEWED_63_SHA, REVIEWED_63), (REVIEWED_SHA, REVIEWED)):
        if index_sha256 == digest:
            return root
    raise ValueError("Unknown R/D training dataset")


def verify_batches(batch_dirs: tuple[Path, ...] = (V2_DATA_ROOT / "batch_01", OUT_B02, OUT_B03, OUT_B04)) -> dict:
    """Verify SHA256SUMS manifests for any present batch_01..04 directories."""
    summary: dict[str, dict[str, object]] = {}
    for batch_dir in batch_dirs:
        sums_path = batch_dir / "SHA256SUMS"
        if not sums_path.is_file():
            summary[batch_dir.name] = {"present": False, "checked": 0}
            continue
        checked = 0
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, rel_path = line.split("  ", 1)
            target = Path(rel_path)
            if not target.is_file():
                target = batch_dir / rel_path
            if sha(target.read_bytes()) != digest:
                raise ValueError(f"Checksum mismatch in {batch_dir.name}: {rel_path}")
            checked += 1
        summary[batch_dir.name] = {"present": True, "checked": checked}
    return summary


def verify(root: Path = VN_FINAL) -> dict:
    if root == VN_FINAL:
        index_sha = VN_FINAL_SHA
        expected = {"R": (7888, 14848, 1346, 0), "D": (8491, 16702, 2204, 0), "val": (985, 2241, 321, 19)}
    elif root == REVIEWED_63:
        index_sha = REVIEWED_63_SHA
        expected = {"R": (7888, 14884, 1362, 0), "D": (8491, 16749, 2227, 0), "val": (985, 2255, 321, 26)}
    elif root == REVIEWED_59:
        index_sha = REVIEWED_59_SHA
        expected = {"R": (7888, 14883, 1362, 0), "D": (8491, 16746, 2227, 0), "val": (985, 2255, 321, 26)}
    elif root in (REVIEWED_17, REVIEWED_25):
        index_sha = REVIEWED_17_SHA if root == REVIEWED_17 else REVIEWED_25_SHA
        expected = {"R": (7888, 14834, 1357, 0), "D": (8491, 16693, 2222, 0), "val": (985, 2255, 321, 26)}
    elif root == REVIEWED:
        index_sha = REVIEWED_SHA
        expected = {"R": (7888, 14834, 1357, 0), "D": (8491, 16681, 2221, 0), "val": (985, 2255, 321, 26)}
    elif root == LOCK:
        index_sha = INDEX_SHA
        expected = {"R": (8036, 14847, 1357, 0), "D": (8639, 16694, 2221, 0), "val": (994, 2231, 321, 30)}
    else:
        raise ValueError(f"Unknown V2 dataset: {root}")

    index = (root / "SHA256SUMS").read_bytes()
    if sha(index) != index_sha or (WEIGHTS.is_file() and sha(WEIGHTS.read_bytes()) != COCO_SHA):
        raise ValueError("Changed SHA256SUMS or COCO checkpoint")

    sums = {}
    for line in index.decode().splitlines():
        digest, name = line.split("  ")
        if not name.startswith("test/"):
            sums[name] = digest

    def checked(name: str) -> bytes:
        raw = (root / name).read_bytes()
        if sha(raw) != sums[name]:
            raise ValueError(name)
        return raw

    for name in sums:
        if "/" not in name:
            checked(name)

    r, d = (yaml.safe_load(checked(f"{key}.yaml")) for key in "RD")
    if (
        r["train"] != "train/images"
        or r["val"] != "val/images"
        or set(r["names"]) != set(range(82))
        or (root != LOCK and "test" in r)
        or r.get("calib_images") != "calib_images.txt"
        or d != dict(r, train=["aug/images", "train/images"])
    ):
        raise ValueError("Unexpected splits or names")

    calib = checked("calib_images.txt").decode("utf-8-sig").splitlines()
    if len(calib) != 400 or len(set(calib)) != 400 or any(
        not name.startswith("train/images/") or name not in sums for name in calib
    ):
        raise ValueError("Invalid calibration list")

    samples = {}
    files = set()
    for split in ("train", "aug", "val"):
        samples[split] = []
        for folder in ("images", "labels"):
            files.update(p.relative_to(root).as_posix() for p in (root / split / folder).iterdir())
    if files != {name for name in sums if "/" in name}:
        raise ValueError("Missing or unexpected train/aug/val files")

    def inspect_row(row):
        image, label = row["image"], row["label"]
        split = image.split("/")[0]
        if split not in samples or label != f"{split}/labels/{Path(image).stem}.txt":
            raise ValueError(image)
        boxes = parse(checked(label))
        if len(boxes) != int(row["boxes"]):
            raise ValueError(label)
        with Image.open(BytesIO(checked(image))) as im:
            im.load()
            return split, (im.width, im.height, boxes)

    records = [item for item in rows(root / "manifest.csv") if item["split"] in ("train", "val")]
    if {item[k] for item in records for k in ("image", "label")} != files:
        raise ValueError("Manifest mismatch")
    with ThreadPoolExecutor(6) as pool:
        for split, sample in pool.map(inspect_row, records):
            samples[split].append(sample)

    result = dict(index_sha256=index_sha, weights_sha256=COCO_SHA, verified=len(sums))
    for key, items in (("R", samples["train"]), ("D", samples["train"] + samples["aug"]), ("val", samples["val"])):
        counts, classes = stats(items)
        counts["id57"] = classes[57]["boxes"]
        if tuple(counts[k] for k in ("images", "boxes", "8_16", "id57")) != expected[key]:
            raise ValueError((key, counts))
        result[key] = counts
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify V2 dataset batches and data/processed_v2 split.")
    parser.add_argument("--target", choices=("processed_v2", "vn_final", "batches", "all"), default="processed_v2")
    args = parser.parse_args()
    out = {}
    if args.target in ("batches", "all"):
        out["batches"] = verify_batches()
    if args.target in ("processed_v2", "vn_final", "all"):
        out["processed_v2"] = verify()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
