"""Consolidated builder for V2 augmented dataset D (stages batch_02, batch_03, batch_04).

Rebuilds the reviewed D1 (padded scenes), D2 (copy-paste pairs), and D3 (reframed
additions + class-57 audit) splits from the locked V1 processed dataset (`data/processed`).
Run from the repository root:
    python src/build_v2_dataset.py --stage batch_02|batch_03|batch_04|all
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from preprocess import Box, POPCOUNT_LUT, compute_active_bbox, phash_u64_from_pil

V1 = Path("data/processed")
V2_DATA_ROOT = Path("data/generalization/v2")
V2_REPORT_ROOT = Path("reports/v2")

OUT_B02 = V2_DATA_ROOT / "batch_02"
REPORT_B02 = V2_REPORT_ROOT / "batch_02"
REVIEW_B02 = Path("configs/batch_02_review.csv")

OUT_B03 = V2_DATA_ROOT / "batch_03"
REPORT_B03 = V2_REPORT_ROOT / "batch_03"
PLAN_B03 = Path("configs/batch_03_pairs.csv")

OUT_B04 = V2_DATA_ROOT / "batch_04"
REPORT_B04 = V2_REPORT_ROOT / "batch_04"
PLAN_B04 = Path("configs/batch_04_pairs.csv")

SEED = 42
LIGHTS = {54, 55}
TRIANGLES_B03 = {22, 72, 73, 75, 76, 77, 81}
PANELS_B03 = {11, 68, 79, 80}
TRI_B04 = {5, 9, 22, 30, 35, 36, 38, 42, 50, 72, 73, 75, 76, 77, 81}
RECT_B04 = {11, 14, 68, 70, 79, 80}


# ---------------------------------------------------------------------------
# Shared utilities (V1 catalog loading, hashing, YOLO parsing, size statistics)
# ---------------------------------------------------------------------------

def rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, items: list[dict]) -> None:
    with Path(path).open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse(data: bytes) -> list[Box]:
    boxes = []
    for line in data.splitlines():
        cid, *values = line.split()
        b = Box(int(cid), *map(float, values))
        if not (
            0 <= b.class_id < 82
            and b.w > 0
            and b.h > 0
            and all(-1e-6 <= v <= 1.000001 for v in b.to_xyxy())
        ):
            raise ValueError(line)
        boxes.append(b)
    return boxes


def encode(boxes: list[Box]) -> bytes:
    return "".join(
        f"{t.class_id} {t.xc:.10f} {t.yc:.10f} {t.w:.10f} {t.h:.10f}\n" for t in boxes
    ).encode()


def size(b: Box, w: int, h: int) -> float:
    return math.sqrt(b.w * w * b.h * h) * min(960 / w, 544 / h)


def edges(box: Box, w: int, h: int) -> tuple[int, int, int, int]:
    return tuple(round(p * dim) for p, dim in zip(box.to_xyxy(), (w, h, w, h)))


def perceptual(frame: np.ndarray) -> np.ndarray:
    im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    active = compute_active_bbox(np.asarray(im.convert("L")))
    return np.array(
        [phash_u64_from_pil(im), phash_u64_from_pil(im.crop(active))], dtype=np.uint64
    )


def stats(samples):
    totals = Counter()
    per_class = [Counter() for _ in range(82)]
    for w, h, boxes in samples:
        totals["images"] += 1
        present, small = set(), set()
        for b in boxes:
            cid = b.class_id
            present.add(cid)
            s = size(b, w, h)
            bucket = (
                "lights"
                if cid in LIGHTS
                else "lt8"
                if s < 8
                else "8_16"
                if s < 16
                else "16_32"
                if s < 32
                else "ge32"
            )
            if bucket == "8_16":
                small.add(cid)
            for counts in (totals, per_class[cid]):
                counts["boxes"] += 1
                counts[bucket] += 1
        for cid in present:
            per_class[cid]["images"] += 1
        for cid in small:
            per_class[cid]["small_images"] += 1
        totals["small_images"] += bool(small)
    return totals, per_class


def inspect(r: dict[str, str]):
    path = Path(r["image"])
    label = Path(r["label"])
    if (
        path.resolve().parent != (V1 / r["split"] / "images").resolve()
        or label.resolve() != (path.parent.parent / "labels" / (path.stem + ".txt")).resolve()
    ):
        raise ValueError(path)
    raw, data = path.read_bytes(), label.read_bytes()
    if (sha(raw), sha(data)) != (r["image_sha256"], r["label_sha256"]):
        raise ValueError(f"Changed V1 file for {path}")
    with Image.open(BytesIO(raw)) as im:
        rgb = im.convert("RGB")
    if rgb.size != (int(r["width"]), int(r["height"])):
        raise ValueError(path)
    active = compute_active_bbox(np.asarray(rgb.convert("L")))
    ph = phash_u64_from_pil(rgb)
    ah = ph if active == (0, 0, *rgb.size) else phash_u64_from_pil(rgb.crop(active))
    return ph, ah, hashlib.md5(raw).hexdigest(), parse(data) if r["split"] == "train" else []


def load_sources():
    for line in (V2_DATA_ROOT / "batch_01/SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ")
        if sha(Path(path).read_bytes()) != digest:
            raise ValueError(path)
    catalog = rows(V2_REPORT_ROOT / "batch_01/v1_catalog.csv")
    split = {r["stem"]: r for r in rows(V1 / "split_manifest.csv")}
    if Counter(r["split"] for r in catalog) != dict(train=8036, val=994, test=1013):
        raise ValueError("Unexpected V1 splits")
    for name in ("train", "val", "test"):
        for key in ("image", "label"):
            expected = {r[key] for r in catalog if r["split"] == name}
            if expected != {p.as_posix() for p in (V1 / name / (key + "s")).iterdir()}:
                raise ValueError(f"Unexpected contents of {name}/{key}s")
    calib = (V1 / "calib_images.txt").read_text(encoding="utf-8-sig").splitlines()
    train_paths = {r["image"] for r in catalog if r["split"] == "train"}
    if len(calib) != 400 or len(set(calib)) != 400 or any((V1 / p).as_posix() not in train_paths for p in calib):
        raise ValueError("Invalid V1 calibration list")
    sources, hashes = [], {"train": [], "eval": []}
    digests = set()
    with ThreadPoolExecutor(6) as pool:
        for r, (ph, ah, md5, boxes) in zip(catalog, pool.map(inspect, catalog)):
            stem = Path(r["image"]).stem
            info = split[stem]
            is_train = r["split"] == "train"
            if info["split"] != r["split"] or info["md5"] != md5 or md5 in digests:
                raise ValueError(stem)
            digests.update((md5, r["image_sha256"]))
            hashes["train" if is_train else "eval"].append((ph, ah))
            if is_train:
                w, h = int(r["width"]), int(r["height"])
                if len(boxes) != int(r["boxes"]):
                    raise ValueError(stem)
                sources.append(
                    dict(
                        source=r["image"],
                        source_label=r["label"],
                        cluster=info["cluster_id"],
                        source_sha256=r["image_sha256"],
                        source_label_sha256=r["label_sha256"],
                        width=w,
                        height=h,
                        seed=SEED,
                        boxes_before=len(boxes),
                        boxes=boxes,
                    )
                )
    for group in hashes:
        hashes[group] = np.asarray(hashes[group], dtype=np.uint64)
    return sources, hashes, digests


def clear_boxes(frame: np.ndarray, boxes: list[Box]) -> bool:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    for b in boxes:
        x, y, u, v = b.to_xyxy()
        patch = gray[round(y * h) : round(v * h), round(x * w) : round(u * w)]
        if np.ptp(patch) < 45 or patch.std() < 12 or cv2.Laplacian(patch, cv2.CV_32F).std() < 12:
            return False
    return True


def pole_patch(frame: np.ndarray) -> np.ndarray:
    """Straighten the striped post below the sign in train/10102."""
    strip = np.stack([frame[205 + i, x : x + 5] for i in range(100) for x in [round(398 + i * 0.082)]])
    return cv2.resize(strip, (3, 34), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Stage 1: batch_02 (D1 — reviewed padded small-sign scenes)
# ---------------------------------------------------------------------------

def plan_b02(sources):
    counts, small = Counter(), Counter()
    for r in sources:
        for b in r["boxes"]:
            counts[b.class_id] += 1
            if b.class_id not in LIGHTS and 8 <= size(b, r["width"], r["height"]) < 16:
                small[b.class_id] += 1
    if (sum(counts.values()), sum(small.values()), len(small)) != (14847, 1357, 42):
        raise ValueError("Train baseline differs from R")
    rng = random.Random(SEED)

    def priority(cid):
        return (small[cid] > 0, counts[cid], small[cid], cid)

    for r in sources:
        w, h = r["width"], r["height"]
        choices = []
        for j, b in enumerate(r["boxes"]):
            s = size(b, w, h)
            if b.class_id in LIGHTS or s < 16:
                continue
            k = min(rng.uniform(0.83, 0.92), (rng.uniform(14, 15.8) if s < 26 else 15.8) / s)
            nw, nh = round(w * k), round(h * k)
            reason = ""
            if k < (0.265 if not small[b.class_id] else 0.5):
                reason = "excess_padding"
            elif any(
                c.class_id not in LIGHTS and size(c, w, h) * math.sqrt(nw * nh / (w * h)) < 8
                for c in r["boxes"]
            ):
                reason = "below_8"
            elif any(min(c.w * nw, c.h * nh) < (4 if c.class_id in LIGHTS else 7) for c in r["boxes"]):
                reason = "short_side"
            elif any(
                min(x * nw, y * nh, (1 - u) * nw, (1 - v) * nh) < 2
                for x, y, u, v in (c.to_xyxy() for c in r["boxes"])
            ):
                reason = "near_edge"
            choices.append((bool(reason), priority(b.class_id), -k, j, s, nw, nh, reason))
        r.update(
            target_class="",
            target_index="",
            s_before="",
            s_after="",
            k="",
            scale_x="",
            scale_y="",
            resized_w="",
            resized_h="",
            left="",
            top="",
            right="",
            bottom="",
            boxes_after="",
            decision="skip",
            reason="no_large_sign",
            image="",
            label="",
            image_sha256="",
            label_sha256="",
            phash="",
            min_eval_bits="",
            min_train_bits="",
            min_added_bits="",
            max_error_px="",
        )
        if choices:
            _, _, neg_k, j, s, nw, nh, reason = min(choices)
            x, y = round((w - nw) * rng.uniform(0.34, 0.66)), round((h - nh) * rng.uniform(0.34, 0.66))
            r.update(
                target_class=r["boxes"][j].class_id,
                target_index=j,
                s_before=s,
                s_after=s * math.sqrt(nw * nh / (w * h)),
                k=-neg_k,
                scale_x=nw / w,
                scale_y=nh / h,
                resized_w=nw,
                resized_h=nh,
                left=x,
                top=y,
                right=w - nw - x,
                bottom=h - nh - y,
                decision="reject",
                reason=reason,
            )
    return sorted((r for r in sources if not r["reason"]), key=lambda r: (priority(r["target_class"]), -r["k"])), small


def pad(frame: np.ndarray, r: dict) -> np.ndarray:
    w, h, x, y = r["width"], r["height"], r["left"], r["top"]
    nw, nh = r["resized_w"], r["resized_h"]
    inner = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    # Diffuse edge colours progressively, without mirroring or repeating objects.
    layer = cv2.copyMakeBorder(inner, y, r["bottom"], x, r["right"], cv2.BORDER_REPLICATE)
    dy, dx = np.ogrid[-y : h - y, -x : w - x]
    distance = np.maximum(np.maximum(-dy, dy - nh + 1), np.maximum(-dx, dx - nw + 1)).astype(np.float32)
    result = layer.astype(np.float32)
    for step in (1, 2, 4, 8, 16, 32, 64):
        layer = cv2.pyrDown(layer)
        alpha = np.clip((distance - step + 1) / step, 0, 1)[:, :, None]
        result += alpha * (cv2.resize(layer, (w, h)) - result)
    result[y : y + nh, x : x + nw] = inner
    return np.rint(result).astype(np.uint8)


def transform(r: dict):
    w, h, x, y = r["width"], r["height"], r["left"], r["top"]
    nw, nh = r["resized_w"], r["resized_h"]
    data = "".join(
        f"{b.class_id} {(b.xc * nw + x) / w:.10f} {(b.yc * nh + y) / h:.10f} "
        f"{b.w * nw / w:.10f} {b.h * nh / h:.10f}\n"
        for b in r["boxes"]
    ).encode()
    out = parse(data)
    error = 0.0
    for a, b in zip(r["boxes"], out, strict=True):
        if a.class_id != b.class_id:
            raise ValueError("Changed class")
        for p, q, scale, offset, dim in zip(
            a.to_xyxy(), b.to_xyxy(), (nw, nh) * 2, (x, y) * 2, (w, h) * 2
        ):
            error = max(error, abs(q * dim - (p * scale + offset)))
    s = size(out[r["target_index"]], w, h)
    if error > 1 or not 8 <= s < 16 or any(size(b, w, h) < 8 for b in out if b.class_id not in LIGHTS):
        raise ValueError(r["source"])
    r.update(s_after=s, max_error_px=error, boxes_after=len(out))
    return data, out


def generate_b02(candidates, small, hashes, digests):
    review = {r["stem"]: r["reason"] for r in rows(REVIEW_B02)}
    used, previews, added = set(), [], []
    targets = Counter()
    for r in candidates:
        cid = r["target_class"]
        if r["cluster"] in used:
            r["reason"] = "same_cluster"
            continue
        if targets[cid] >= 40 or small[cid] >= 100:
            r.update(decision="skip", reason="class_limit")
            continue
        source = Path(r["source"])
        frame = cv2.imread(str(source))
        thumb = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (48, 36), interpolation=cv2.INTER_AREA)
        ids = {b.class_id for b in r["boxes"]} - LIGHTS
        if any(
            ids & seen and cv2.matchTemplate(prev, thumb[5:-5, 6:-6], cv2.TM_CCOEFF_NORMED).max() >= 0.85
            for seen, prev in previews
        ):
            r["reason"] = "similar_scene"
            continue
        labels, boxes = transform(r)
        output = pad(frame, r)
        if not clear_boxes(output, boxes):
            r["reason"] = "low_detail"
            continue
        ok, buf = cv2.imencode(".png", output, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise OSError(source)
        raw = buf.tobytes()
        digest, md5 = sha(raw), hashlib.md5(raw).hexdigest()
        with Image.open(BytesIO(raw)) as im:
            ph = phash_u64_from_pil(im)
            area = compute_active_bbox(np.asarray(im.convert("L")))
            ah = ph if area == (0, 0, *im.size) else phash_u64_from_pil(im.crop(area))
        r.update(image_sha256=digest, label_sha256=sha(labels), phash=f"{ph:016x}")
        pair = np.array([ph, ah], dtype=np.uint64)
        for group, values in hashes.items():
            distances = POPCOUNT_LUT[(values ^ pair).view(np.uint8).reshape(-1, 8)].sum(axis=1)
            r[f"min_{group}_bits"] = int(distances.min())
        if added:
            r["min_added_bits"] = min(
                (int(a) ^ int(b)).bit_count() for prev in added for a, b in zip(prev, pair)
            )
        if r["min_eval_bits"] <= 6:
            r.update(decision="quarantine", reason="near_eval")
            continue
        if digest in digests or md5 in digests or r["min_train_bits"] <= 6 or (added and r["min_added_bits"] <= 6):
            r["reason"] = "duplicate"
            continue
        previews.append((ids, thumb))
        added.append(pair)
        digests.update((digest, md5))
        used.add(r["cluster"])
        targets[cid] += 1
        r["reason"] = review.pop(source.stem)
        if r["reason"]:
            continue
        image = OUT_B02 / "train/images" / f"d_{source.stem}.png"
        label = OUT_B02 / "train/labels" / f"d_{source.stem}.txt"
        image.write_bytes(raw)
        label.write_bytes(labels)
        r.update(image=image.as_posix(), label=label.as_posix(), decision="accept")
        yield r
    if review:
        raise ValueError("Candidate set changed. Recheck the visual review.")


def report_b02(sources, accepted):
    names = [r["classes-vn"] for r in rows(V1 / "classes.csv")]
    extra = []
    final_hashes = [int(r["phash"], 16) for r in accepted]
    for i, r in enumerate(accepted):
        r["min_added_bits"] = min(
            ((final_hashes[i] ^ h).bit_count() for j, h in enumerate(final_hashes) if i != j),
            default="",
        )
        after = parse(Path(r["label"]).read_bytes())
        extra.append((r["width"], r["height"], after))
    base = [(r["width"], r["height"], r.pop("boxes")) for r in sources]
    write_csv(OUT_B02 / "manifest.csv", sources)
    metrics = ("images", "boxes", "lights", "lt8", "8_16", "16_32", "ge32", "small_images")
    summary, classes = [], [dict(id=i, name=n) for i, n in enumerate(names)]
    for group, samples in (("R", base), ("added", extra), ("D", base + extra)):
        total, per_class = stats(samples)
        covered = sum(c["8_16"] > 0 for c in per_class)
        summary.append(dict(group=group, **{m: total[m] for m in metrics}, covered=covered, missing=80 - covered))
        for row, c in zip(classes, per_class):
            row.update({f"{group}_{m}": c[m] for m in metrics})
    write_csv(REPORT_B02 / "theo_lop.csv", classes)
    write_csv(REPORT_B02 / "tong_hop.csv", summary)
    reasons = Counter((r["decision"], r["reason"]) for r in sources)
    write_csv(REPORT_B02 / "loc_anh.csv", [dict(decision=d, reason=k, images=v) for (d, k), v in reasons.items()])
    notes = {r["stem"]: r["review_note"] for r in rows(REVIEW_B02) if r["review_note"]}
    reviewed = []
    for r in sources:
        stem = Path(r["source"]).stem
        if stem in notes:
            ratio = r["resized_w"] * r["resized_h"] / (r["width"] * r["height"])
            reviewed.append(
                dict(
                    source=r["source"],
                    target_class=r["target_class"],
                    boxes=r["boxes_before"],
                    padding_pct=round(100 * (1 - ratio), 3),
                    decision=r["decision"],
                    reason=r["reason"],
                    note=notes[stem],
                )
            )
    assert len(reviewed) == len(notes) == 46 and all(r["padding_pct"] > 75 for r in reviewed)
    write_csv(REPORT_B02 / "ra_soat_dem.csv", sorted(reviewed, key=lambda r: -r["padding_pct"]))
    print(summary, reasons)


def run_batch_02() -> None:
    for folder in (OUT_B02, REPORT_B02):
        if folder.exists():
            raise FileExistsError(folder)
    cv2.setNumThreads(1)
    sources, hashes, digests = load_sources()
    candidates, small = plan_b02(sources)
    OUT_B02.mkdir(parents=True)
    REPORT_B02.mkdir(parents=True)
    for sub in ("images", "labels"):
        (OUT_B02 / "train" / sub).mkdir(parents=True)
    accepted = list(generate_b02(candidates, small, hashes, digests))
    if not accepted:
        raise ValueError("No valid candidates")
    cfg = yaml.safe_load((V1 / "data.yaml").read_text(encoding="utf-8"))
    cfg.update(
        train=["train/images", "../../../processed/train/images"],
        val="../../../processed/val/images",
        test="../../../processed/test/images",
        calib_images="../../../processed/calib_images.txt",
    )
    (OUT_B02 / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    report_b02(sources, accepted)
    files = [p for d in (OUT_B02, REPORT_B02) for p in d.rglob("*") if p.is_file()]
    files.extend([V1 / "calib_images.txt", REVIEW_B02])
    (OUT_B02 / "SHA256SUMS").write_text(
        "".join(f"{sha(p.read_bytes())}  {p.as_posix()}\n" for p in sorted(files)), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Stage 2: batch_03 (D2 — reviewed Copy-Paste pairs from V1 train)
# ---------------------------------------------------------------------------

def face(frame: np.ndarray, box: Box, w: int, h: int):
    """Trim the background outside the road sign before area downsampling."""
    x, y, u, v = edges(box, frame.shape[1], frame.shape[0])
    if min(u - x, v - y) < 20 or min(x, y) < 0 or box.class_id in LIGHTS | {57}:
        raise ValueError("Invalid donor")
    roi = frame[y:v, x:u]
    a = np.zeros(roi.shape[:2], np.uint8)
    right, bottom = u - x - 1, v - y - 1
    if box.class_id in TRIANGLES_B03:
        cv2.fillConvexPoly(a, np.int32([[right // 2, 0], [right, bottom], [0, bottom]]), 255)
    elif box.class_id in PANELS_B03:
        a[:] = 255
    else:
        cv2.ellipse(a, (right, bottom), (right, bottom), 0, 0, 360, 255, -1, shift=1)
    alpha = a.astype(np.float32) / 255
    rgb = cv2.resize(roi * alpha[:, :, None], (w, h), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)[:, :, None]
    return rgb / np.maximum(alpha, 1e-6), alpha


def compose(frame, boxes, index, donor, sign, mode, stem, post=None, location=None):
    h, w = frame.shape[:2]
    rng = random.Random(f"{SEED}/{stem}")
    lo = max(0, math.floor(min(b.xc - b.w / 2 for b in boxes) * w) - 6)
    hi = min(w, math.ceil(max(b.xc + b.w / 2 for b in boxes) * w) + 6)
    width = max(round(w * rng.uniform(0.69, 0.86)), hi - lo, round(h * 0.92))
    if width > w:
        raise ValueError("Invalid width")
    left = rng.randint(max(0, hi - width), min(w - width, lo))
    W, H = round(width * 544 / h), 544
    if h == w and (location or stem == "4323"):
        W = round(width * 900 / w)
    if width > w or W > 960:
        raise ValueError("Invalid crop")
    scene = cv2.resize(frame[:, left : left + width], (W, H), interpolation=cv2.INTER_CUBIC)
    out = [Box(b.class_id, (b.xc * w - left) / width, b.yc, b.w * w / width, b.h) for b in boxes]
    old = out[index]
    cid = sign.class_id
    if (
        mode not in ("replace", "above", "below", "post")
        or (mode != "post" and old.class_id in LIGHTS)
        or cid in {b.class_id for b in boxes}
    ):
        raise ValueError("Invalid placement")
    x, y, u, v = edges(old, W, H)
    if cid in TRIANGLES_B03 or cid in (79, 80):
        dw, dh = 17, 14
    else:
        dw, dh = 15, 15
    l, t = round(old.xc * W - dw / 2), round(old.yc * H - dh / 2)
    if mode == "post":
        cx, cy = location
        l, t = round((cx * w / 240 - left) * W / width - dw / 2), round(cy * 4 - dh / 2)
        x, y, u, v = l, t, l + dw, t + dh
    elif mode == "above":
        t = y - dh - 1
    elif mode == "below":
        t = v + 1
    extent = 34 if mode == "post" else 0
    if not (2 <= l <= W - dw - 2 and 2 <= t <= H - dh - extent - 2):
        raise ValueError("Outside frame")
    replace = mode == "replace"
    for i, b in enumerate(out):
        if replace and i == index:
            continue
        x1, y1, x2, y2 = b.to_xyxy()
        if not (x2 * W <= l or x1 * W >= l + dw or y2 * H <= t or y1 * H >= t + dh + extent):
            raise ValueError("Overlap")
        if replace and not (x2 * W <= x - 1 or x1 * W >= u + 1 or y2 * H <= y - 1 or y1 * H >= v + 1):
            raise ValueError("Crowded replacement")
    rgb, alpha = face(donor, sign, dw, dh)
    local = scene[max(0, y - 12) : v + 12, max(0, x - 12) : u + 12]
    light = np.clip(np.percentile(local, 95), 104, 244)
    if cid in (20, 25):
        low, high = np.percentile(rgb[alpha[:, :, 0] > 0.6], (3, 97))
        rgb = np.clip((rgb - low) * 184 / max(high - low, 1) + 30, 15, 240)
    gain = np.clip(light / max(1, np.percentile(rgb[alpha[:, :, 0] > 0.6], 97)), 0.5, 2.0)
    rgb = rgb * gain * 0.89 + local.mean(axis=(0, 1)) * 0.11
    if replace and stem == "4323":
        start = round((253 - left) * W / width)
        end = round((319 - left) * W / width)
        patch = scene[230:340, start:end]
        ramp = np.linspace(0, 1, end - start)[None, :, None]
        patch[:] = (1 - ramp) * patch[:, :1] + ramp * patch[:, -1:]
        scene[t + dh : 340, l + 6 : l + 9] = scene[t + dh : 340, l + 6 : l + 9] * 0.35 + 85
    elif replace:
        if max(u - x, v - y) > 26:
            raise ValueError("Replacement too large")
        mask = np.zeros((H, W), np.uint8)
        mask[y - 1 : v + 1, x - 1 : u + 1] = 255
        scene = cv2.inpaint(scene, mask, 3, cv2.INPAINT_TELEA)
    if extent:
        pole = scene[v : v + extent, l + dw // 2 - 1 : l + dw // 2 + 2]
        opacity = np.array([0.38, 0.91, 0.38], np.float32)[None, :, None]
        pole[:] = np.clip(post * (light / 225) * opacity + pole * (1 - opacity), 0, 255)
    target = scene[t : t + dh, l : l + dw]
    target[:] = np.clip(np.rint(rgb * alpha + target * (1 - alpha)), 0, 255)
    target[:] = cv2.GaussianBlur(scene[t - 1 : t + dh + 1, l - 1 : l + dw + 1], (3, 3), 0.45)[1:-1, 1:-1]
    box = Box(cid, (l + dw / 2) / W, (t + dh / 2) / H, dw / W, dh / H)
    if replace:
        out[index] = box
    else:
        out.append(box)
    data = encode(out)
    check = parse(data)
    if not np.array_equal(edges(check[index if replace else -1], W, H), (l, t, l + dw, t + dh)):
        raise ValueError("YOLO round-trip mismatch")
    return scene, data, left, width


def validate_b03(before, after, index, mode, w, h, left, width, W, H, cid):
    target = index if mode == "replace" else len(before)
    if len(after) != len(before) + (mode != "replace"):
        raise ValueError("Unexpected box count")
    pasted = after[target]
    if pasted.class_id != cid or not 8 <= size(pasted, W, H) < 16:
        raise ValueError("Wrong target")
    errors = []
    for i, box in enumerate(after):
        if i == target:
            expected = edges(box, W, H)
        else:
            old = before[i]
            if box.class_id != old.class_id or size(box, W, H) < 8 <= size(old, w, h):
                raise ValueError("Damaged source label")
            x, y, u, v = old.to_xyxy()
            expected = ((x * w - left) * W / width, y * H, (u * w - left) * W / width, v * H)
        actual = np.multiply(box.to_xyxy(), (W, H, W, H))
        errors.append(max(abs(actual - expected)))
    if max(errors) > 1e-5:
        raise ValueError("Box mismatch")
    return target, max(errors)


def build_b03(sources, hashes, digests):
    train = {Path(r["source"]).stem: r for r in sources}
    prev = [r for r in rows(OUT_B02 / "manifest.csv") if r["decision"] == "accept"]
    used = {r["cluster"] for r in prev}
    digests.update(r["image_sha256"] for r in prev)
    hashes["batch02"] = np.stack([perceptual(cv2.imread(r["image"])) for r in prev])
    post = pole_patch(cv2.imread(train["10102"]["source"]))
    donors = set()
    accepted, added, fingerprints, files = [], [], [], []
    for pair in rows(PLAN_B03):
        stem, donor = pair["host"], pair["donor"]
        src, ref = train[stem], train[donor]
        if src["cluster"] in used or src["cluster"] == ref["cluster"]:
            raise ValueError(f"Repeated cluster {stem}")
        i, j, mode = int(pair["anchor"]), int(pair["donor_index"]), pair["mode"]
        if donor in donors or not 0 <= j < len(ref["boxes"]) or not (
            (mode == "post" and i == -1) or (mode != "post" and 0 <= i < len(src["boxes"]))
        ):
            raise ValueError(f"Invalid pair {stem}")
        donors.add(donor)
        location = (int(pair["x"]), int(pair["y"])) if mode == "post" else None
        before, sign = src["boxes"], ref["boxes"][j]
        scene, data, left, width = compose(
            cv2.imread(src["source"]), before, i, cv2.imread(ref["source"]), sign, mode, stem, post, location
        )
        H, W = scene.shape[:2]
        after = parse(data)
        target, error = validate_b03(
            before, after, i, mode, src["width"], src["height"], left, width, W, H, sign.class_id
        )
        ok, raw = cv2.imencode(".png", scene, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise OSError(stem)
        digest = sha(raw)
        p = perceptual(scene)
        distances = {f"min_{group}_bits": int(np.bitwise_count(values ^ p).min()) for group, values in hashes.items()}
        if digest in digests or min(distances.values()) <= 6:
            raise ValueError(f"Duplicate {stem} {distances}")
        image, label = OUT_B03 / f"train/images/cp_{stem}.png", OUT_B03 / f"train/labels/cp_{stem}.txt"
        record = dict(
            **pair,
            decision="accept",
            seed=SEED,
            cluster=src["cluster"],
            target_class=sign.class_id,
            target_index=target,
            boxes_before=len(before),
            boxes_after=len(after),
            left=left,
            crop_w=width,
            width=W,
            height=H,
            s_before=size(sign, ref["width"], ref["height"]),
            s_after=size(after[target], W, H),
            max_error_px=error,
            post_source="10102" if location else "",
            image=image.as_posix(),
            label=label.as_posix(),
            image_sha256=digest,
            label_sha256=sha(data),
            phash=f"{p[0]:016x}",
            active_phash=f"{p[1]:016x}",
            **distances,
        )
        for prefix, source in (("host_", src), ("donor_", ref)):
            for key in ("source", "source_label", "source_sha256", "source_label_sha256"):
                record[prefix + key] = source[key]
        used.add(src["cluster"])
        digests.add(digest)
        accepted.append(record)
        added.append((W, H, after))
        fingerprints.append(p)
        files.extend(((image, raw.tobytes()), (label, data)))
    for row, p in zip(accepted, fingerprints):
        distance = min(int(np.bitwise_count(q ^ p).min()) for q in fingerprints if p is not q)
        if distance <= 6:
            raise ValueError("Duplicate in batch")
        row["min_added_bits"] = distance
    base = [(r["width"], r["height"], r["boxes"]) for r in sources]
    d1 = base + [(int(r["width"]), int(r["height"]), parse(Path(r["label"]).read_bytes())) for r in prev]
    return files, base, d1, added, accepted


def report_b03(base, d1, added, accepted):
    metrics = ("images", "boxes", "lights", "lt8", "8_16", "16_32", "ge32", "small_images")
    counts = Counter(r["target_class"] for r in accepted)
    classes = [dict(id=i, name=r["classes-vn"], pasted=counts[i]) for i, r in enumerate(rows(V1 / "classes.csv"))]
    summary = []
    for group, samples in (("R", base), ("D1", d1), ("added", added), ("D2", d1 + added)):
        total, per_class = stats(samples)
        covered = sum(c["8_16"] > 0 for c in per_class)
        summary.append(dict(group=group, **{m: total[m] for m in metrics}, covered=covered, missing=80 - covered))
        for row, c in zip(classes, per_class):
            row.update({f"{group}_{m}": c[m] for m in metrics})
    assert all(classes[i]["D1_8_16"] == 0 and classes[i]["added_8_16"] >= counts[i] for i in counts)
    write_csv(OUT_B03 / "manifest.csv", accepted)
    write_csv(REPORT_B03 / "theo_lop.csv", classes)
    write_csv(REPORT_B03 / "tong_hop.csv", summary)
    print(summary)


def run_batch_03() -> None:
    for folder in (OUT_B03, REPORT_B03):
        if folder.exists():
            raise FileExistsError(folder)
    for line in (OUT_B02 / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ")
        if sha(Path(path).read_bytes()) != digest:
            raise ValueError(path)
    cv2.setNumThreads(1)
    files, *results = build_b03(*load_sources())
    cfg = yaml.safe_load((OUT_B02 / "data.yaml").read_text(encoding="utf-8"))
    cfg["train"] = ["train/images", "../batch_02/train/images", "../../../processed/train/images"]
    OUT_B03.mkdir(parents=True)
    REPORT_B03.mkdir(parents=True)
    for sub in ("images", "labels"):
        (OUT_B03 / "train" / sub).mkdir(parents=True)
    for path, content in files:
        path.write_bytes(content)
    (OUT_B03 / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    report_b03(*results)
    paths = [p for d in (OUT_B03, REPORT_B03) for p in d.rglob("*") if p.is_file()]
    paths.extend([PLAN_B03, V1 / "calib_images.txt", OUT_B02 / "SHA256SUMS", Path(__file__)])
    (OUT_B03 / "SHA256SUMS").write_text(
        "".join(f"{sha(p.read_bytes())}  {p.as_posix()}\n" for p in sorted(paths)), encoding="utf-8"
    )


# ---------------------------------------------------------------------------
# Stage 3: batch_04 (D3 — reviewed reframed additions + class-57 audit)
# ---------------------------------------------------------------------------

def reframe(stem: str, frame: np.ndarray, labels: list[Box]):
    h, w = frame.shape[:2]
    rng = random.Random(f"{SEED}/04/{stem}")
    x0 = max(0, min(int((t.xc - t.w / 2) * w) - 5 for t in labels))
    x1 = min(w, max(int((t.xc + t.w / 2) * w) + 6 for t in labels))
    width = max(round(w * rng.uniform(0.62, 0.84)), x1 - x0, round(0.87 * h))
    if width > w:
        raise ValueError("Narrow source")
    left = rng.randint(max(0, x1 - width), min(x0, w - width))
    W = round(544 * width / h)
    if W > 960:
        raise ValueError("Wide source")
    scene = cv2.resize(frame[:, left : left + width], (W, 544), interpolation=cv2.INTER_CUBIC)
    gamma = rng.uniform(0.82, 0.96) if scene.mean() < 115 else rng.uniform(1.04, 1.20)
    warmth = rng.uniform(-0.035, 0.035)
    lut = np.power(np.arange(256) / 255, gamma)[:, None] * np.array([1 - warmth, 1, 1 + warmth])
    scene = cv2.LUT(scene, np.clip(np.rint(lut * 255), 0, 255).astype(np.uint8).reshape(256, 1, 3))
    boxes = [Box(t.class_id, (t.xc * w - left) / width, t.yc, t.w * w / width, t.h) for t in labels]
    return scene, boxes, left, width


def paste(scene, boxes, i, mode, donor, sign, post=None, position=None):
    H, W = scene.shape[:2]
    cid = sign.class_id
    if mode not in ("above", "below", "replace", "post") or cid in LIGHTS | {57}:
        raise ValueError("Invalid placement")
    if cid in {t.class_id for t in boxes}:
        raise ValueError("Repeated class")
    dw, dh = (17, 14) if cid in TRI_B04 | {79, 80} else (15, 15)
    if mode == "post":
        cx, cy = position
        x = l = round(cx * W / 144 - dw / 2)
        y = top = round(cy * H / 90 - dh / 2)
        u, v = l + dw, top + dh
    else:
        if boxes[i].class_id in LIGHTS:
            raise ValueError("Light anchor")
        x, y, u, v = edges(boxes[i], W, H)
        l = round(boxes[i].xc * W - dw / 2)
        top = {"above": y - dh - 1, "below": v + 1, "replace": v - dh}[mode]
    r, bot = l + dw, top + dh
    end = bot + (34 if mode == "post" else 0)
    if min(l, top, W - r, H - end, x, y, W - u, H - v) < 2:
        raise ValueError("Edge")
    for j, box in enumerate(boxes):
        if j == i and mode != "post":
            continue
        X, Y, U, V = edges(box, W, H)
        if not (U < l or X > r or V < top or Y > end):
            raise ValueError("Overlap")
        if mode == "replace" and not (U < x - 1 or X > u + 1 or V < y - 1 or Y > v + 1):
            raise ValueError("Crowded")
    if mode == "replace" and max(u - x, v - y) > 25:
        raise ValueError("Large replacement")
    proxy = 22 if cid in TRI_B04 else 68 if cid in RECT_B04 else 16
    rgb, alpha = face(donor, Box(proxy, sign.xc, sign.yc, sign.w, sign.h), dw, dh)
    local = scene[max(0, y - 14) : v + 14, max(0, x - 14) : u + 14]
    light = np.clip(np.percentile(local, 96), 125, 242)
    low, high = np.percentile(rgb[alpha[:, :, 0] > 0.65], (3, 97))
    if high - low < 55:
        raise ValueError("Low donor contrast")
    rgb = (rgb - low) * ((light - 28) / (high - low)) + 28
    rgb = np.clip(rgb, 8, 250) * 0.90 + local.mean(axis=(0, 1)) * 0.10
    if mode == "replace":
        mask = np.zeros((H, W), np.uint8)
        mask[y - 1 : v + 1, x - 1 : u + 1] = 255
        scene[:] = cv2.inpaint(scene, mask, 3, cv2.INPAINT_TELEA)
    if mode == "post":
        pole = scene[bot:end, l + dw // 2 - 1 : l + dw // 2 + 2]
        opacity = np.array([0.38, 0.91, 0.38], np.float32)[None, :, None]
        pole[:] = np.clip(post * (light / 225) * opacity + pole * (1 - opacity), 0, 255)
    roi = scene[top:bot, l:r]
    roi[:] = np.rint(rgb * alpha + roi * (1 - alpha))
    roi[:] = cv2.GaussianBlur(scene[top - 1 : bot + 1, l - 1 : r + 1], (3, 3), 0.48)[1:-1, 1:-1]
    box = Box(cid, (l + r) / 2 / W, (top + bot) / 2 / H, dw / W, dh / H)
    if mode == "replace":
        boxes[i] = box
    else:
        boxes.append(box)
    return (l, top, r, bot)


def audit57() -> None:
    splits = {r["stem"]: r for r in rows(V1 / "split_manifest.csv")}
    tens = {"4409", "4411", "4412", "4413", "4415", "4416", "4417", "4418", "4419"}
    forties = {
        "4021", "4094", "4130", "4255", "4265", "4366", "4367", "4369", "4392",
        "4393", "4433", "4434", "4435", "4436", "4580", "4581", "4583",
    }
    audit, crops = [], []
    for row in rows(V2_REPORT_ROOT / "batch_01/v1_catalog.csv"):
        for j, box in enumerate(parse(Path(row["label"]).read_bytes())):
            if box.class_id != 57:
                continue
            stem = Path(row["image"]).stem
            split = splits[stem]
            raw = Path("data/raw/dataset") / split["orig_split"] / "labels" / (split["orig_stem"] + ".txt")
            raw_bytes = raw.read_bytes()
            if int(raw_bytes.splitlines()[j].split()[0]) != 57:
                raise ValueError(raw)
            frame = cv2.imread(row["image"])
            l, t, r, v = edges(box, frame.shape[1], frame.shape[0])
            crop = cv2.resize(frame[t:v, l:r], (88, 88), interpolation=cv2.INTER_CUBIC)
            if stem in forties or 3627 <= int(stem) <= 3904:
                value, action, suggested = "40", "review_as_2", 2
            elif stem in tens and not (stem in {"4411", "4412", "4413"} and j == 1):
                value, action, suggested = "10", "keep_57", 57
            else:
                value, action, suggested = "", "unresolved", ""
            tile = cv2.copyMakeBorder(crop, 0, 35, 1, 1, cv2.BORDER_CONSTANT)
            cv2.putText(tile, f"{stem} #{j}", (2, 102), 0, 0.42, (255, 255, 255))
            cv2.putText(tile, row["split"] + " " + (value or "?"), (2, 118), 0, 0.43, (70, 230, 255))
            crops.append(tile)
            audit.append(
                dict(
                    split=row["split"],
                    stem=stem,
                    index=j,
                    width=r - l,
                    height=v - t,
                    raw_label=raw.as_posix(),
                    raw_sha256=sha(raw_bytes),
                    label=row["label"],
                    image=row["image"],
                    original_id=57,
                    read_kmh=value,
                    suggested_id=suggested,
                    action=action,
                )
            )
    assert Counter(r["split"] for r in audit) == dict(train=81, val=30, test=13)
    write_csv(REPORT_B04 / "lop_57.csv", audit)
    while len(crops) % 12:
        crops.append(np.zeros_like(crops[0]))
    sheet = np.vstack([np.hstack(crops[i : i + 12]) for i in range(0, len(crops), 12)])
    if not cv2.imwrite(str(REPORT_B04 / "lop_57.png"), sheet):
        raise OSError("Audit image")


def generate_b04(train, previous, hashes, digests):
    post = pole_patch(cv2.imread(train["10102"]["source"]))
    previous_clusters = {r["cluster"] for r in previous}
    hashes["previous"] = np.stack([perceptual(cv2.imread(r["image"])) for r in previous])
    digests.update(r["image_sha256"] for r in previous)
    fingerprints, manifest, added = [], [], []
    plan = rows(PLAN_B04)
    donors = Counter(r["donor"] for r in plan if r["donor"])
    if not donors or max(donors.values()) > 4:
        raise ValueError("Check donor reuse")
    for pair in plan:
        stem, mode, dn = pair["host"], pair["mode"], pair["donor"]
        src = train[stem]
        labels = src["boxes"]
        i = int(pair["anchor"])
        valid = i == -1 if mode == "post" else 0 <= i < len(labels)
        if src["cluster"] in previous_clusters or not valid or any(t.class_id == 57 for t in labels):
            raise ValueError(stem)
        previous_clusters.add(src["cluster"])
        frame = cv2.imread(src["source"])
        scene, ts, left, width = reframe(stem, frame, labels)
        H, W = scene.shape[:2]
        ref, sign = src, labels[i]
        if mode == "crop":
            if dn or pair["donor_index"]:
                raise ValueError("Unexpected donor")
            expected = None
        else:
            ref = train[dn]
            j = int(pair["donor_index"])
            if ref["cluster"] == src["cluster"] or not 0 <= j < len(ref["boxes"]) or any(
                t.class_id == 57 for t in ref["boxes"]
            ):
                raise ValueError(dn)
            sign = ref["boxes"][j]
            position = (int(pair["x"]), int(pair["y"])) if mode == "post" else None
            expected = paste(scene, ts, i, mode, cv2.imread(ref["source"]), sign, post, position)
        data = encode(ts)
        after = parse(data)
        k = i if mode in ("replace", "crop") else len(labels)
        if len(after) != len(labels) + int(k == len(labels)) or after[k].class_id != sign.class_id:
            raise ValueError("Unexpected labels")
        errors = []
        for j, t in enumerate(after):
            if expected and j == k:
                xyxy = expected
            else:
                old = labels[j]
                if old.class_id != t.class_id:
                    raise ValueError("Changed class")
                x, y, u, v = old.to_xyxy()
                xyxy = ((x * src["width"] - left) * W / width, y * H, (u * src["width"] - left) * W / width, v * H)
            errors.append(max(abs(np.multiply(t.to_xyxy(), (W, H, W, H)) - xyxy)))
        sizes = [size(t, W, H) for t in after if t.class_id not in LIGHTS]
        if (
            max(errors) > 1e-5
            or min(sizes) < 8
            or not 8 <= size(after[k], W, H) < 16
            or sign.class_id in LIGHTS
            or not clear_boxes(scene, after)
        ):
            raise ValueError(f"Review geometry/detail {stem}")
        p = perceptual(scene)
        nearest = {
            f"min_{group}_bits": int(np.bitwise_count(group_hashes ^ p).min())
            for group, group_hashes in hashes.items()
        }
        ok, raw = cv2.imencode(".png", scene, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise OSError(stem)
        digest = sha(raw)
        if min(nearest.values()) <= 6 or digest in digests:
            raise ValueError(f"Near duplicate {stem}")
        fingerprints.append(p)
        digests.add(digest)
        image = OUT_B04 / f"train/images/d3_{stem}.png"
        label = OUT_B04 / f"train/labels/d3_{stem}.txt"
        image.write_bytes(raw)
        label.write_bytes(data)
        row = dict(
            **pair,
            seed=SEED,
            decision="accept",
            cluster=src["cluster"],
            left=left,
            crop_w=width,
            post_source="10102" if mode == "post" else "",
            width=W,
            height=H,
            boxes_before=len(labels),
            boxes_after=len(after),
            target_index=k,
            target_class=sign.class_id,
            s_before=size(sign, ref["width"], ref["height"]),
            s_after=size(after[k], W, H),
            small=sum(s < 16 for s in sizes),
            max_error_px=max(errors),
            image=image.as_posix(),
            label=label.as_posix(),
            image_sha256=digest,
            label_sha256=sha(data),
            phash=f"{p[0]:016x}",
            active_phash=f"{p[1]:016x}",
            **nearest,
        )
        for prefix, source in (("host_", src), ("donor_", ref)):
            for key in ("source", "source_label", "source_sha256", "source_label_sha256"):
                row[prefix + key] = source[key] if prefix == "host_" or dn else ""
        manifest.append(row)
        added.append((W, H, after))
    matrix = np.stack(fingerprints)
    for i, row in enumerate(manifest):
        d = np.bitwise_count(matrix ^ matrix[i])
        d[i] = 64
        row["min_added_bits"] = int(d.min())
        if d.min() <= 8:
            raise ValueError("Repeated output")
    write_csv(OUT_B04 / "manifest.csv", manifest)
    return added


def report_b04(sources, previous, added):
    base = [(r["width"], r["height"], r["boxes"]) for r in sources]
    d2 = base + [(int(r["width"]), int(r["height"]), parse(Path(r["label"]).read_bytes())) for r in previous]
    metrics = ("images", "boxes", "lights", "lt8", "8_16", "16_32", "ge32", "small_images")
    classes = [dict(id=i, name=r["classes-vn"]) for i, r in enumerate(rows(V1 / "classes.csv"))]
    summary = []
    for group, samples in (("R", base), ("D2", d2), ("added", added), ("D3", d2 + added)):
        total, per = stats(samples)
        covered = sum(x["8_16"] > 0 for x in per)
        under10 = sum(x["8_16"] < 10 for i, x in enumerate(per) if i not in LIGHTS)
        summary.append(
            dict(group=group, **{m: total[m] for m in metrics}, covered=covered, missing=80 - covered, under10=under10)
        )
        for row, x in zip(classes, per):
            row.update({f"{group}_{m}": x[m] for m in metrics})
    assert summary[1]["8_16"] == 1596 and not classes[57]["added_boxes"]
    for row in classes:
        row["priority"] = int(row["id"] not in LIGHTS and row["D2_8_16"] < 10)
    write_csv(REPORT_B04 / "theo_lop.csv", classes)
    write_csv(REPORT_B04 / "tong_hop.csv", summary)
    print(summary)


def run_batch_04() -> None:
    for directory in (OUT_B04, REPORT_B04):
        if directory.exists():
            raise FileExistsError(directory)
    cv2.setNumThreads(1)
    prev = []
    for batch in (OUT_B02, OUT_B03):
        for line in (batch / "SHA256SUMS").read_text().splitlines():
            digest, path = line.split("  ")
            if sha(Path(path).read_bytes()) != digest:
                raise ValueError(path)
        prev.extend(r for r in rows(batch / "manifest.csv") if r["decision"] == "accept")
    sources, hashes, digests = load_sources()
    train = {Path(r["source"]).stem: r for r in sources}
    for sub in ("images", "labels"):
        (OUT_B04 / "train" / sub).mkdir(parents=True)
    REPORT_B04.mkdir(parents=True)
    audit57()
    added = generate_b04(train, prev, hashes, digests)
    report_b04(sources, prev, added)
    cfg = yaml.safe_load((OUT_B03 / "data.yaml").read_text(encoding="utf-8"))
    cfg["train"].insert(1, "../batch_03/train/images")
    (OUT_B04 / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    files = [p for d in (OUT_B04, REPORT_B04) for p in d.rglob("*") if p.is_file()]
    files.extend([PLAN_B04, OUT_B03 / "SHA256SUMS", Path(__file__), V1 / "calib_images.txt"])
    (OUT_B04 / "SHA256SUMS").write_text(
        "".join(f"{sha(p.read_bytes())}  {p.as_posix()}\n" for p in sorted(files)), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V2 augmented dataset D stages (batch_02..04).")
    parser.add_argument("--stage", choices=("batch_02", "batch_03", "batch_04", "all"), required=True)
    args = parser.parse_args()
    if args.stage in ("batch_02", "all"):
        run_batch_02()
    if args.stage in ("batch_03", "all"):
        run_batch_03()
    if args.stage in ("batch_04", "all"):
        run_batch_04()


if __name__ == "__main__":
    main()
