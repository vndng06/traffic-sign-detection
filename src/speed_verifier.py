"""Selective Coarse-to-Fine Speed-Sign Verifier (YOLO11n-cls / YOLO26n-cls, 128x128, 13 classes).

Trains strictly on vn_final/D (train + aug) using a cluster-grouped internal
train/dev split so vn_final/val (985 images) stays 100% unseen until evaluation
and vn_final/test is never touched.

Classes (13):
  0..11: All 12 speed-limit classes in D.yaml:
         (2:40, 12:60, 39:50, 40:70, 41:80, 57:10, 58:100, 59:110, 60:120, 61:20, 62:30, 63:90)
  12:    other_bg (non-speed signs + low-IoU background crops from train)

Class 57 (10 km/h) has 0 real samples in vn_final/D train+aug. To train cleanly
without touching val and without introducing a synthetic-texture domain shortcut:
  - Programmatic QCVN 41 P.127 renderer generates ~200 synthetic 10 km/h crops
    AND ~40 synthetic crops for each of the other 11 speed classes (20-120 km/h)
    strictly inside cls_train, composited on real background patches from train.
  - Checkpoint selection (best.pt) uses Macro-F1 strictly on the 12 REAL-image
    classes in cls_dev (clean + simulated-14px), with synthetic 10 km/h dev
    accuracy logged separately.

Usage:
  python src/speed_verifier.py --dry-run --arch yolo26n-cls
  python src/speed_verifier.py --preview-synth
  python src/speed_verifier.py --train --arch yolo26n-cls --out runs/v2/speed_verifier_yolo26n_cls_13
  python src/speed_verifier.py --eval-val --arch yolo26n-cls --weights runs/v2/speed_verifier_yolo26n_cls_13/best.pt
"""
import argparse
import copy
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["YOLO_OFFLINE"] = os.environ.get("YOLO_OFFLINE", "false")
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from ultralytics.nn.tasks import ClassificationModel

from build_v2_dataset import LIGHTS, parse, rows, sha
from verify_v2_dataset import VN_FINAL

# All 12 speed-limit classes in D.yaml (including 57 = 10km/h via QCVN 41 synthesis)
SPEED_CLASS_IDS = (2, 12, 39, 40, 41, 57, 58, 59, 60, 61, 62, 63)
SPEED_VALUES = {
    2: "40", 12: "60", 39: "50", 40: "70", 41: "80", 57: "10",
    58: "100", 59: "110", 60: "120", 61: "20", 62: "30", 63: "90",
}
SPEED_TRIGGER_IDS = frozenset(SPEED_CLASS_IDS)
DET_TO_CLS = {cid: idx for idx, cid in enumerate(SPEED_CLASS_IDS)}
CLS_TO_DET = {idx: cid for idx, cid in enumerate(SPEED_CLASS_IDS)}
SPEED_10_DET_ID = 57
SPEED_10_CLS_IDX = DET_TO_CLS[SPEED_10_DET_ID]  # 5
OTHER_CLASS_IDX = len(SPEED_CLASS_IDS)          # 12
NUM_CLASSES = OTHER_CLASS_IDX + 1               # 13
CLASS_LABELS = tuple(f"speed_{SPEED_VALUES[cid]}" for cid in SPEED_CLASS_IDS) + ("other_bg",)
REAL_DEV_CLASS_INDICES = tuple(i for i in range(NUM_CLASSES) if i != SPEED_10_CLS_IDX)
CROP_SIZE = 128
CROP_MARGIN = 0.10
SUPPORTED_ARCHS = ("yolo11n-cls", "yolo26n-cls")


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_bold_fonts():
    """Find available bold sans-serif TrueType fonts on Windows or Linux (Kaggle)."""
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/tahomabd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    found = [p for p in candidates if Path(p).is_file()]
    return found


_FONT_PATHS = _find_bold_fonts()


def render_qcvn41_speed_sign(text, bg_patch_bgr, rng, size=CROP_SIZE):
    """Render a realistic QCVN 41 P.127 speed-limit sign composited onto a real train background patch.

    Includes horizontal foreshortening (w/h in 0.45..1.0), perspective tilt, realistic
    weathered Vietnamese daylight colors, red-border bleed, noise, blur, and resolution degradation.
    """
    canvas = 256
    sign_rgba = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    draw = ImageDraw.Draw(sign_rgba)

    # Realistic Vietnamese outdoor palette (desaturated, slightly warm/cool daylight)
    red_r = int(rng.integers(145, 212))
    red_g = int(rng.integers(28, 68))
    red_b = int(rng.integers(28, 68))
    white_v = int(rng.integers(205, 246))
    tint = rng.integers(-10, 11, size=3)
    white_rgb = tuple(int(np.clip(white_v + t, 180, 252)) for t in tint)
    ink_v = int(rng.integers(18, 68))
    ink_rgb = tuple(int(np.clip(ink_v + t // 2, 10, 85)) for t in tint)

    # Circle geometry with thin outer white rim + thick QCVN 41 red ring
    pad = int(rng.integers(14, 28))
    r_outer = canvas // 2 - pad
    cx = cy = canvas // 2
    rim_w = max(2, int(r_outer * rng.uniform(0.02, 0.05)))
    red_w = int(r_outer * rng.uniform(0.15, 0.22))

    draw.ellipse((cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer), fill=(*white_rgb, 255))
    r_red = r_outer - rim_w
    draw.ellipse((cx - r_red, cy - r_red, cx + r_red, cy + r_red), fill=(red_r, red_g, red_b, 255))
    r_inner = r_red - red_w
    draw.ellipse((cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner), fill=(*white_rgb, 255))

    # Draw bold condensed digits (QCVN 41 style: slightly narrow digits centered inside white circle)
    digit_layer = Image.new("RGBA", (canvas, canvas), (0, 0, 0, 0))
    ddraw = ImageDraw.Draw(digit_layer)
    n_chars = len(text)
    if _FONT_PATHS:
        font_path = _FONT_PATHS[int(rng.integers(0, len(_FONT_PATHS)))]
        fsize = int(r_inner * (rng.uniform(1.18, 1.42) if n_chars == 2 else rng.uniform(0.84, 1.00)))
        font = ImageFont.truetype(font_path, fsize)
        bbox = ddraw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = (canvas - tw) / 2 - bbox[0]
        ty = (canvas - th) / 2 - bbox[1]
        ddraw.text((tx, ty), text, fill=(*ink_rgb, 255), font=font)
        # Slightly condense digits horizontally like QCVN 41 road-sign typography
        condense = float(rng.uniform(0.74, 0.92))
        new_w = max(8, int(round(canvas * condense)))
        condensed = digit_layer.resize((new_w, canvas), Image.Resampling.BILINEAR)
        x_off = (canvas - new_w) // 2
        sign_rgba.alpha_composite(condensed, dest=(x_off, 0))
    else:
        # Fallback to OpenCV Hershey bold font
        arr = np.zeros((canvas, canvas), dtype=np.uint8)
        fscale = 2.6 if n_chars == 2 else 1.9
        thick = int(rng.integers(7, 11))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fscale, thick)
        cv2.putText(arr, text, ((canvas - tw) // 2, (canvas + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, fscale, 255, thick, cv2.LINE_AA)
        d_rgba = np.zeros((canvas, canvas, 4), dtype=np.uint8)
        d_rgba[..., :3] = ink_rgb
        d_rgba[..., 3] = arr
        sign_rgba.alpha_composite(Image.fromarray(d_rgba, mode="RGBA"))

    # Apply directional shading gradient (sunlight / overcast sky)
    rgba_np = np.array(sign_rgba, dtype=np.float32)
    yy, xx = np.mgrid[0:canvas, 0:canvas].astype(np.float32) / canvas - 0.5
    ang = float(rng.uniform(0, 2 * math.pi))
    grad = (xx * math.cos(ang) + yy * math.sin(ang)) * float(rng.uniform(-0.22, 0.22))
    rgba_np[..., :3] = np.clip(rgba_np[..., :3] * (1.0 + grad[..., None]), 0, 255)

    # Horizontal foreshortening (w/h = 0.45..1.0) + mild rotation + perspective warp
    aspect = float(rng.uniform(0.45, 1.02))
    target_h = int(canvas * rng.uniform(0.74, 0.88))
    target_w = max(24, int(round(target_h * aspect)))
    sign_bgr = cv2.cvtColor(rgba_np[..., :3].astype(np.uint8), cv2.COLOR_RGB2BGR)
    sign_a = rgba_np[..., 3] / 255.0

    # Slight perspective warp before scaling
    src_pts = np.float32([[0, 0], [canvas, 0], [canvas, canvas], [0, canvas]])
    jit = canvas * 0.06
    dst_pts = src_pts + rng.uniform(-jit, jit, size=(4, 2)).astype(np.float32)
    H = cv2.getPerspectiveTransform(src_pts, dst_pts)
    sign_bgr = cv2.warpPerspective(sign_bgr, H, (canvas, canvas), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    sign_a = cv2.warpPerspective(sign_a, H, (canvas, canvas), flags=cv2.INTER_LINEAR, borderValue=0.0)

    # Mild rotation (+-12 deg)
    rot_ang = float(rng.uniform(-12.0, 12.0))
    M = cv2.getRotationMatrix2D((canvas * 0.5, canvas * 0.5), rot_ang, 1.0)
    sign_bgr = cv2.warpAffine(sign_bgr, M, (canvas, canvas), flags=cv2.INTER_LINEAR)
    sign_a = cv2.warpAffine(sign_a, M, (canvas, canvas), flags=cv2.INTER_LINEAR)

    # Resize sign to foreshortened (target_w, target_h) and place on real train background patch
    sign_bgr_s = cv2.resize(sign_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    sign_a_s = cv2.resize(sign_a, (target_w, target_h), interpolation=cv2.INTER_AREA)
    sign_a_s = cv2.GaussianBlur(sign_a_s, (3, 3), 0)

    # Crop-shaped canvas matching extract_crop's 10% margin around the foreshortened sign
    # (so when resized to 128x128 it matches exact detector crop aspect distortion!)
    box_w = int(round(target_w * (1.0 + 2 * CROP_MARGIN * rng.uniform(0.75, 1.35))))
    box_h = int(round(target_h * (1.0 + 2 * CROP_MARGIN * rng.uniform(0.75, 1.35))))
    box_w, box_h = max(target_w + 4, box_w), max(target_h + 4, box_h)
    bg = cv2.resize(bg_patch_bgr, (box_w, box_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    ox = max(0, min(box_w - target_w, (box_w - target_w) // 2 + int(rng.integers(-6, 7))))
    oy = max(0, min(box_h - target_h, (box_h - target_h) // 2 + int(rng.integers(-6, 7))))
    roi = bg[oy:oy + target_h, ox:ox + target_w]
    alpha = sign_a_s[..., None]
    bg[oy:oy + target_h, ox:ox + target_w] = roi * (1.0 - alpha) + sign_bgr_s.astype(np.float32) * alpha
    comp = np.clip(bg, 0, 255).astype(np.uint8)

    # Match real camera resolution & noise (downscale to 12..38 px on short side, then resize to 128x128)
    sim_h = int(rng.integers(14, 48))
    sim_w = max(10, int(round(sim_h * (box_w / box_h))))
    low = cv2.resize(comp, (sim_w, sim_h), interpolation=cv2.INTER_AREA)
    if rng.random() < 0.7:
        noise = rng.normal(0.0, float(rng.uniform(2.0, 9.0)), size=low.shape)
        low = np.clip(low.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        q = int(rng.integers(45, 88))
        ok, buf = cv2.imencode(".jpg", low, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                low = dec
    return cv2.resize(low, (size, size), interpolation=cv2.INTER_LINEAR)


def extract_crop(img_bgr, box_xyxy, margin=CROP_MARGIN, size=CROP_SIZE, jitter_rng=None):
    """Crop BGR image around xyxy box with fractional margin and resize to size x size."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if jitter_rng is not None:
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        cx += jitter_rng.uniform(-0.12, 0.12) * bw
        cy += jitter_rng.uniform(-0.12, 0.12) * bh
        bw *= jitter_rng.uniform(0.88, 1.15)
        bh *= jitter_rng.uniform(0.88, 1.15)
        x1, y1, x2, y2 = cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5
    dx, dy = bw * margin, bh * margin
    ix1 = max(0, int(math.floor(x1 - dx)))
    iy1 = max(0, int(math.floor(y1 - dy)))
    ix2 = min(w, int(math.ceil(x2 + dx)))
    iy2 = min(h, int(math.ceil(y2 + dy)))
    if ix2 <= ix1:
        ix2 = min(w, ix1 + 1)
    if iy2 <= iy1:
        iy2 = min(h, iy1 + 1)
    patch = img_bgr[iy1:iy2, ix1:ix2]
    if patch.size == 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    interp = cv2.INTER_AREA if min(patch.shape[:2]) > size else cv2.INTER_LINEAR
    return cv2.resize(patch, (size, size), interpolation=interp)


def simulate_small_blur(crop_bgr, rng, fixed_side=None):
    """Downscale-upscale simulation so classifier learns blurry 10-26px speed digits."""
    size = crop_bgr.shape[0]
    side = fixed_side if fixed_side is not None else int(rng.integers(10, 27))
    small = cv2.resize(crop_bgr, (side, side), interpolation=cv2.INTER_AREA)
    up_interp = cv2.INTER_LINEAR if (fixed_side is not None or rng.random() < 0.7) else cv2.INTER_CUBIC
    return cv2.resize(small, (size, size), interpolation=up_interp)


def augment_crop(crop_bgr, rng):
    """Photometric + geometric crop augmentation. NEVER flips horizontally or vertically."""
    out = crop_bgr.copy()
    h, w = out.shape[:2]

    if rng.random() < 0.55:
        out = simulate_small_blur(out, rng)
    if rng.random() < 0.45:
        angle = float(rng.uniform(-10.0, 10.0))
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < 0.65:
        alpha = float(rng.uniform(0.72, 1.28))
        beta = float(rng.uniform(-28.0, 28.0))
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        gamma = float(rng.uniform(0.70, 1.40))
        lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0, 0, 255).astype(np.uint8)
        out = cv2.LUT(out, lut)
    if rng.random() < 0.25:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.25:
        q = int(rng.integers(45, 92))
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


def crop_to_tensor(crop_bgr):
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    arr = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(arr)


def box_iou_single(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, ua + ub - inter)


def build_crop_records(dataset_root=VN_FINAL, split_manifest=Path("data/processed/split_manifest.csv"),
                       dev_frac=0.15, seed=42, max_other_train=1400, max_other_dev=250,
                       synth_10_train=200, synth_other_speed_train=40, synth_10_dev=40):
    """Build zero-leakage cluster-grouped train/dev crop records strictly from vn_final/D train+aug.

    Returns (train_records, dev_real_records, dev_synth10_records).
    """
    rng = np.random.default_rng(seed)
    sm = pd.read_csv(split_manifest, dtype={"stem": str}, usecols=["split", "stem", "cluster_id"])
    train_clusters = sm[sm["split"] == "train"].set_index("stem")["cluster_id"].to_dict()

    speed_train_items = []
    speed_aug_items = []
    other_sign_candidates = []
    bg_image_pool = []

    for r in rows(dataset_root / "manifest.csv"):
        if r["split"] != "train":
            continue
        rel_img = r["image"]
        folder = rel_img.split("/")[0]
        if folder not in ("train", "aug"):
            raise ValueError(f"Unexpected train folder: {rel_img}")
        with Image.open(dataset_root / rel_img) as im:
            w, h = im.size
        boxes = parse((dataset_root / r["label"]).read_bytes())
        all_xyxy = []
        for b in boxes:
            x1 = (b.xc - b.w * 0.5) * w
            y1 = (b.yc - b.h * 0.5) * h
            x2 = (b.xc + b.w * 0.5) * w
            y2 = (b.yc + b.h * 0.5) * h
            all_xyxy.append((x1, y1, x2, y2, b.class_id))

        if folder == "aug":
            for x1, y1, x2, y2, cid in all_xyxy:
                if cid in DET_TO_CLS and cid != SPEED_10_DET_ID:
                    speed_aug_items.append(dict(
                        image=rel_img, cluster_id=-1, bbox=[x1, y1, x2, y2],
                        cls_idx=DET_TO_CLS[cid], det_cid=cid, source="aug_speed",
                    ))
        else:
            stem = Path(rel_img).stem
            cl = int(train_clusters[stem])
            bg_image_pool.append((rel_img, cl, w, h, [b[:4] for b in all_xyxy]))
            for x1, y1, x2, y2, cid in all_xyxy:
                if cid in DET_TO_CLS and cid != SPEED_10_DET_ID:
                    speed_train_items.append(dict(
                        image=rel_img, cluster_id=cl, bbox=[x1, y1, x2, y2],
                        cls_idx=DET_TO_CLS[cid], det_cid=cid, source="train_speed",
                    ))
                elif cid not in LIGHTS and cid != SPEED_10_DET_ID:
                    other_sign_candidates.append(dict(
                        image=rel_img, cluster_id=cl, bbox=[x1, y1, x2, y2],
                        cls_idx=OTHER_CLASS_IDX, det_cid=cid, source="train_other_sign",
                    ))

    # Stratified cluster-grouped split across real speed-bearing clusters
    cluster_to_classes = defaultdict(set)
    for item in speed_train_items:
        cluster_to_classes[item["cluster_id"]].add(item["cls_idx"])
    class_to_clusters = defaultdict(list)
    for cl, cset in cluster_to_classes.items():
        for c in cset:
            class_to_clusters[c].append(cl)

    dev_clusters, train_only_clusters = set(), set()
    for c in sorted(class_to_clusters, key=lambda k: len(class_to_clusters[k])):
        c_list = sorted(class_to_clusters[c])
        target_dev = max(2, int(round(len(c_list) * dev_frac)))
        already_dev = sum(1 for cl in c_list if cl in dev_clusters)
        remaining = [cl for cl in c_list if cl not in dev_clusters and cl not in train_only_clusters]
        rng.shuffle(remaining)
        need = max(0, target_dev - already_dev)
        dev_clusters.update(remaining[:need])
        train_only_clusters.update(remaining[need:])

    all_clusters = sorted({cl for _, cl, _, _, _ in bg_image_pool})
    unassigned = [cl for cl in all_clusters if cl not in dev_clusters and cl not in train_only_clusters]
    rng.shuffle(unassigned)
    n_dev_extra = int(round(len(unassigned) * dev_frac))
    dev_clusters.update(unassigned[:n_dev_extra])
    train_only_clusters.update(unassigned[n_dev_extra:])
    assert not (dev_clusters & train_only_clusters), "Cluster overlap between train and dev!"

    train_records = [it for it in speed_train_items if it["cluster_id"] in train_only_clusters] + speed_aug_items
    dev_records = [it for it in speed_train_items if it["cluster_id"] in dev_clusters]

    def sample_bg_boxes(pool_imgs, count):
        out = []
        if not pool_imgs or count <= 0:
            return out
        img_order = rng.permutation(len(pool_imgs))
        attempts = ptr = 0
        while len(out) < count and attempts < count * 20:
            attempts += 1
            rel_img, cl, w, h, gt_boxes = pool_imgs[img_order[ptr % len(img_order)]]
            ptr += 1
            side = float(rng.uniform(28.0, 96.0))
            if w <= side + 2 or h <= side + 2:
                continue
            x1 = float(rng.uniform(0, w - side))
            y1 = float(rng.uniform(0, h * 0.65 - min(side, h * 0.60)))  # upper/mid road-sky context
            y1 = max(0.0, min(h - side, y1))
            cand = (x1, y1, x1 + side, y1 + side)
            if all(box_iou_single(cand, gb) < 0.05 for gb in gt_boxes):
                out.append((rel_img, cl, list(cand)))
        return out

    def add_other(pool_signs, pool_imgs, limit):
        out = []
        n_signs = int(round(limit * 0.65))
        n_bg = limit - n_signs
        idx = rng.permutation(len(pool_signs))[:n_signs]
        for i in idx:
            out.append(pool_signs[i])
        for rel_img, cl, cand in sample_bg_boxes(pool_imgs, n_bg):
            out.append(dict(
                image=rel_img, cluster_id=cl, bbox=cand,
                cls_idx=OTHER_CLASS_IDX, det_cid=-1, source="train_bg_patch",
            ))
        return out

    train_bg_pool = [x for x in bg_image_pool if x[1] in train_only_clusters]
    dev_bg_pool = [x for x in bg_image_pool if x[1] in dev_clusters]

    train_records.extend(add_other(
        [it for it in other_sign_candidates if it["cluster_id"] in train_only_clusters],
        train_bg_pool, max_other_train,
    ))
    dev_records.extend(add_other(
        [it for it in other_sign_candidates if it["cluster_id"] in dev_clusters],
        dev_bg_pool, max_other_dev,
    ))

    # Add clean QCVN 41 synthetic crops strictly in cls_train:
    # ~200 for missing class 57 (10 km/h) + ~40 for each of the other 11 speed classes (anti-shortcut!)
    total_synth_train = synth_10_train + 11 * synth_other_speed_train
    synth_bgs_tr = sample_bg_boxes(train_bg_pool, total_synth_train)
    cursor = 0
    for cid in SPEED_CLASS_IDS:
        n_syn = synth_10_train if cid == SPEED_10_DET_ID else synth_other_speed_train
        for k in range(n_syn):
            rel_img, cl, cand = synth_bgs_tr[cursor % len(synth_bgs_tr)]
            cursor += 1
            train_records.append(dict(
                image=rel_img, cluster_id=cl, bbox=cand,
                cls_idx=DET_TO_CLS[cid], det_cid=cid,
                source="synth_qcvn41", synth_text=SPEED_VALUES[cid],
                synth_seed=int(seed * 100000 + cid * 1000 + k),
            ))

    # Independent synthetic 10 km/h dev check (using dev_bg_pool clusters only, never mixed into real dev Macro-F1)
    synth_bgs_dv = sample_bg_boxes(dev_bg_pool, synth_10_dev)
    dev_synth10_records = []
    for k, (rel_img, cl, cand) in enumerate(synth_bgs_dv):
        dev_synth10_records.append(dict(
            image=rel_img, cluster_id=cl, bbox=cand,
            cls_idx=SPEED_10_CLS_IDX, det_cid=SPEED_10_DET_ID,
            source="synth_qcvn41_dev", synth_text="10",
            synth_seed=int(seed * 200000 + k),
        ))

    # Strict zero-leakage invariants
    tr_cl = {r["cluster_id"] for r in train_records if r["cluster_id"] >= 0}
    dv_cl = {r["cluster_id"] for r in dev_records + dev_synth10_records if r["cluster_id"] >= 0}
    assert not (tr_cl & dv_cl), "Cluster leakage between train and dev!"
    assert all(r["source"] not in ("aug_speed", "synth_qcvn41") for r in dev_records)
    assert all(not r["image"].startswith(("val/", "test/")) for r in train_records + dev_records + dev_synth10_records)
    return train_records, dev_records, dev_synth10_records


class SpeedCropDataset(Dataset):
    """In-memory cached real + QCVN 41 synthetic crops from vn_final/D."""

    def __init__(self, records, dataset_root, train=True, simulate_small_side=None, seed=42):
        self.records = records
        self.dataset_root = Path(dataset_root)
        self.train = train
        self.simulate_small_side = simulate_small_side
        self.base_crops = [None] * len(records)

        by_img = defaultdict(list)
        for i, rec in enumerate(records):
            by_img[rec["image"]].append((i, rec))

        for rel_img, items in by_img.items():
            img = cv2.imread(str(self.dataset_root / rel_img))
            if img is None:
                raise FileNotFoundError(self.dataset_root / rel_img)
            h, w = img.shape[:2]
            for i, rec in items:
                if rec["source"].startswith("synth_qcvn41"):
                    x1, y1, x2, y2 = [int(round(v)) for v in rec["bbox"]]
                    bg = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)].copy()
                    if bg.size == 0:
                        bg = np.full((64, 64, 3), 180, dtype=np.uint8)
                    if self.train:
                        # Store raw bg patch so each epoch renders a fresh QCVN 41 variant!
                        self.base_crops[i] = ("synth", bg, rec["synth_text"])
                    else:
                        crop = render_qcvn41_speed_sign(rec["synth_text"], bg, np.random.default_rng(rec["synth_seed"]))
                        if self.simulate_small_side is not None:
                            crop = simulate_small_blur(crop, np.random.default_rng(seed + i), fixed_side=self.simulate_small_side)
                        self.base_crops[i] = ("fixed", crop)
                elif self.train:
                    x1, y1, x2, y2 = rec["bbox"]
                    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                    pad_x, pad_y = bw * 0.45, bh * 0.45
                    rx1 = max(0, int(math.floor(x1 - pad_x)))
                    ry1 = max(0, int(math.floor(y1 - pad_y)))
                    rx2 = min(w, int(math.ceil(x2 + pad_x)))
                    ry2 = min(h, int(math.ceil(y2 + pad_y)))
                    roi = img[ry1:ry2, rx1:rx2].copy()
                    local_box = (x1 - rx1, y1 - ry1, x2 - rx1, y2 - ry1)
                    self.base_crops[i] = ("real", roi, local_box)
                else:
                    crop = extract_crop(img, rec["bbox"], margin=CROP_MARGIN, size=CROP_SIZE)
                    if self.simulate_small_side is not None:
                        crop = simulate_small_blur(crop, np.random.default_rng(seed + i), fixed_side=self.simulate_small_side)
                    self.base_crops[i] = ("fixed", crop)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        label = int(self.records[idx]["cls_idx"])
        entry = self.base_crops[idx]
        if entry[0] == "synth":
            rng = np.random.default_rng()
            crop = render_qcvn41_speed_sign(entry[2], entry[1], rng, size=CROP_SIZE)
            crop = augment_crop(crop, rng)
        elif entry[0] == "real":
            rng = np.random.default_rng()
            crop = extract_crop(entry[1], entry[2], margin=CROP_MARGIN, size=CROP_SIZE, jitter_rng=rng)
            crop = augment_crop(crop, rng)
        else:
            crop = entry[1]
        return crop_to_tensor(crop), label


def build_classifier(arch="yolo26n-cls", pretrained_path=None, dropout=0.2, num_classes=NUM_CLASSES):
    """Build YOLO11n-cls or YOLO26n-cls with 13 outputs, loading ImageNet conv weights if provided."""
    if arch not in SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported arch: {arch}")
    model = ClassificationModel(f"{arch}.yaml", nc=num_classes, verbose=False)
    model.model[-1].drop.p = dropout
    if pretrained_path:
        from ultralytics import YOLO
        src = YOLO(str(pretrained_path)).model.state_dict()
        dst = model.state_dict()
        compatible = {k: v for k, v in src.items() if k in dst and dst[k].shape == v.shape}
        missing, unexpected = model.load_state_dict(compatible, strict=False)
        if unexpected or not all("linear" in k for k in missing):
            raise RuntimeError(f"Unexpected pretrained load keys: missing={missing}, unexpected={unexpected}")
    return model


def macro_f1_score(y_true, y_pred, class_indices):
    f1s = {}
    for c in class_indices:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s[c] = (2 * tp / denom) if denom > 0 else 0.0
    return float(np.mean(list(f1s.values()))), f1s


def evaluate_cls_loader(model, loader, device, class_indices=REAL_DEV_CLASS_INDICES):
    model.eval()
    ys, preds, probs_list = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            out = model(x)
            probs = out[0] if isinstance(out, tuple) else torch.softmax(out, dim=1)
            ys.append(y.numpy())
            preds.append(probs.argmax(dim=1).cpu().numpy())
            probs_list.append(probs.cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    probs_all = np.concatenate(probs_list)
    acc = float(np.mean(y_true == y_pred))
    mf1, per_cls_f1 = macro_f1_score(y_true, y_pred, class_indices)
    return dict(acc=acc, macro_f1=mf1, per_cls_f1=per_cls_f1, y_true=y_true, y_pred=y_pred, probs=probs_all)


def preview_synthetic(out_path=Path("reports/v2/speed_verifier_study/synthetic_qcvn41_preview.png")):
    """Save a visual grid of synthetic QCVN 41 crops (10 km/h + 20..120 km/h) on real train bg patches."""
    tr_recs, _, _ = build_crop_records(max_other_train=50, max_other_dev=20, synth_10_train=12, synth_other_speed_train=1, synth_10_dev=4)
    synth_recs = [r for r in tr_recs if r["source"] == "synth_qcvn41"]
    tiles = []
    # Show 10 synthetic '10 km/h' + 10 other speed signs
    picked = [r for r in synth_recs if r["det_cid"] == SPEED_10_DET_ID][:10] + [r for r in synth_recs if r["det_cid"] != SPEED_10_DET_ID][:10]
    for r in picked:
        im = cv2.imread(str(VN_FINAL / r["image"]))
        x1, y1, x2, y2 = [int(round(v)) for v in r["bbox"]]
        bg = im[max(0, y1):min(im.shape[0], y2), max(0, x1):min(im.shape[1], x2)]
        crop = render_qcvn41_speed_sign(r["synth_text"], bg, np.random.default_rng(r["synth_seed"]))
        tile = np.full((154, 140, 3), 24, dtype=np.uint8)
        tile[6:134, 6:134] = crop
        cv2.putText(tile, f"synth {r['synth_text']} km/h", (8, 149), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1)
        tiles.append(tile)
    cols = 5
    nrows = math.ceil(len(tiles) / cols)
    sheet = np.full((nrows * 154, cols * 140, 3), 16, dtype=np.uint8)
    for i, t in enumerate(tiles):
        rr, cc = divmod(i, cols)
        sheet[rr * 154:(rr + 1) * 154, cc * 140:(cc + 1) * 140] = t
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)
    return str(out_path)


def dry_run(arch="yolo26n-cls"):
    seed_everything(42)
    model = build_classifier(arch=arch, pretrained_path=None, dropout=0.2)
    x = torch.rand(4, 3, CROP_SIZE, CROP_SIZE)
    y = torch.tensor([0, SPEED_10_CLS_IDX, 7, OTHER_CLASS_IDX], dtype=torch.long)
    model.train()
    logits = model(x)
    assert logits.shape == (4, NUM_CLASSES)
    loss = nn.CrossEntropyLoss(label_smoothing=0.05)(logits, y)
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert all(math.isfinite(g) for g in grad_norms) and sum(grad_norms) > 0
    model.eval()
    with torch.no_grad():
        probs, eval_logits = model(x)
    assert probs.shape == (4, NUM_CLASSES) and eval_logits.shape == (4, NUM_CLASSES)
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(4), atol=1e-4, rtol=1e-4)
    return dict(
        arch=arch,
        device="cpu",
        parameters=sum(p.numel() for p in model.parameters()),
        num_classes=NUM_CLASSES,
        crop_size=CROP_SIZE,
        loss=float(loss.item()),
        finite_gradients=True,
    )


def train_verifier(out_dir, arch="yolo26n-cls", dataset_root=VN_FINAL,
                   split_manifest=Path("data/processed/split_manifest.csv"),
                   pretrained=None, epochs=60, batch_size=64, lr=1e-3, seed=42):
    seed_everything(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 4))
        cv2.setNumThreads(1)
    if pretrained is None:
        pretrained = f"ckpt/pretrained/{arch}.pt"

    train_records, dev_records, dev_synth10_records = build_crop_records(dataset_root, split_manifest, seed=seed)
    tr_counts = Counter(r["cls_idx"] for r in train_records)
    dv_counts = Counter(r["cls_idx"] for r in dev_records)
    print(f"[{arch}] Train crops ({len(train_records)}):", {CLASS_LABELS[k]: tr_counts[k] for k in range(NUM_CLASSES)}, flush=True)
    print(f"[{arch}] Dev real ({len(dev_records)}) + synth10 ({len(dev_synth10_records)}):",
          {CLASS_LABELS[k]: dv_counts[k] for k in REAL_DEV_CLASS_INDICES}, flush=True)

    train_ds = SpeedCropDataset(train_records, dataset_root, train=True, seed=seed)
    dev_clean_ds = SpeedCropDataset(dev_records, dataset_root, train=False, simulate_small_side=None, seed=seed)
    dev_small_ds = SpeedCropDataset(dev_records, dataset_root, train=False, simulate_small_side=14, seed=seed)
    dev_s10_ds = SpeedCropDataset(dev_synth10_records, dataset_root, train=False, simulate_small_side=None, seed=seed)

    sample_weights = [1.0 / (tr_counts[r["cls_idx"]] ** 0.75) for r in train_records]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_records), replacement=True)
    num_workers = 0 if device.type == "cpu" else 2
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    dev_clean_loader = DataLoader(dev_clean_ds, batch_size=128, shuffle=False, num_workers=num_workers)
    dev_small_loader = DataLoader(dev_small_ds, batch_size=128, shuffle=False, num_workers=num_workers)
    dev_s10_loader = DataLoader(dev_s10_ds, batch_size=128, shuffle=False, num_workers=num_workers)

    model = build_classifier(arch=arch, pretrained_path=pretrained, dropout=0.2).to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_epoch = 0
    history = []
    t0 = time.monotonic()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_seen = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                decay = 0.995 * (1.0 - math.exp(-epoch / 5.0))
                for ep, mp in zip(ema.parameters(), model.parameters()):
                    ep.mul_(decay).add_(mp, alpha=1.0 - decay)
                for eb, mb in zip(ema.buffers(), model.buffers()):
                    eb.copy_(mb)
            total_loss += float(loss.item()) * len(y)
            n_seen += len(y)
        scheduler.step()

        # Select strictly on the 12 REAL-image classes in cls_dev (clean + small14); track synth10 separately
        clean_ev = evaluate_cls_loader(ema, dev_clean_loader, device, REAL_DEV_CLASS_INDICES)
        small_ev = evaluate_cls_loader(ema, dev_small_loader, device, REAL_DEV_CLASS_INDICES)
        s10_ev = evaluate_cls_loader(ema, dev_s10_loader, device, (SPEED_10_CLS_IDX,))
        combo = 0.5 * (clean_ev["macro_f1"] + small_ev["macro_f1"])
        row = dict(
            epoch=epoch,
            train_loss=total_loss / max(1, n_seen),
            lr=optimizer.param_groups[0]["lr"],
            dev_real_clean_acc=clean_ev["acc"],
            dev_real_clean_mF1=clean_ev["macro_f1"],
            dev_real_small14_acc=small_ev["acc"],
            dev_real_small14_mF1=small_ev["macro_f1"],
            dev_synth10_acc=s10_ev["acc"],
            combo_score=combo,
        )
        history.append(row)
        if combo > best_score:
            best_score = combo
            best_epoch = epoch
            torch.save(
                dict(
                    arch=arch,
                    num_classes=NUM_CLASSES,
                    state_dict=ema.state_dict(),
                    class_labels=CLASS_LABELS,
                    speed_class_ids=SPEED_CLASS_IDS,
                    crop_size=CROP_SIZE,
                    crop_margin=CROP_MARGIN,
                    epoch=epoch,
                    combo_score=combo,
                    dev_real_clean_mF1=clean_ev["macro_f1"],
                    dev_real_small14_mF1=small_ev["macro_f1"],
                    dev_synth10_acc=s10_ev["acc"],
                ),
                out / "best.pt",
            )
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"[{arch}] Ep {epoch:02d}/{epochs} | loss={row['train_loss']:.4f} | "
                f"real_clean_mF1={row['dev_real_clean_mF1']:.4f} | real_s14_mF1={row['dev_real_small14_mF1']:.4f} | "
                f"synth10_acc={row['dev_synth10_acc']:.4f} | best={best_score:.4f}@{best_epoch}",
                flush=True,
            )

    ckpt = torch.load(out / "best.pt", map_location=device, weights_only=False)
    ema.load_state_dict(ckpt["state_dict"])
    final_clean = evaluate_cls_loader(ema, dev_clean_loader, device, REAL_DEV_CLASS_INDICES)
    final_small = evaluate_cls_loader(ema, dev_small_loader, device, REAL_DEV_CLASS_INDICES)
    final_s10 = evaluate_cls_loader(ema, dev_s10_loader, device, (SPEED_10_CLS_IDX,))
    per_cls_rows = []
    for c in range(NUM_CLASSES):
        per_cls_rows.append(dict(
            cls_idx=c, label=CLASS_LABELS[c], det_cid=CLS_TO_DET.get(c, -1),
            train_count=tr_counts[c], dev_real_count=dv_counts[c],
            dev_real_clean_f1=final_clean["per_cls_f1"].get(c, float("nan")),
            dev_real_small14_f1=final_small["per_cls_f1"].get(c, float("nan")),
        ))
    pd.DataFrame(per_cls_rows).to_csv(out / "dev_per_class.csv", index=False)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)

    meta = dict(
        arch=arch,
        num_classes=NUM_CLASSES,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        seconds=time.monotonic() - t0,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        pretrained=str(pretrained),
        train_crops=len(train_records),
        dev_real_crops=len(dev_records),
        dev_synth10_crops=len(dev_synth10_records),
        best_epoch=best_epoch,
        best_combo_score=best_score,
        best_dev_real_clean_acc=final_clean["acc"],
        best_dev_real_clean_mF1=final_clean["macro_f1"],
        best_dev_real_small14_acc=final_small["acc"],
        best_dev_real_small14_mF1=final_small["macro_f1"],
        best_dev_synth10_acc=final_s10["acc"],
        class_labels=list(CLASS_LABELS),
        speed_class_ids=list(SPEED_CLASS_IDS),
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    sums = "".join(
        f"{sha(p.read_bytes())}  {p.relative_to(out).as_posix()}\n"
        for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS"
    )
    (out / "SHA256SUMS").write_text(sums, encoding="utf-8")
    print("COMPLETE speed_verifier", arch, best_epoch, f"{best_score:.4f}", flush=True)


def apply_verifier_policy(predictions, cls_probs_by_idx, mode="relabel_only",
                          tau_relabel=0.60, tau_reject=0.85, tau_10=None,
                          trigger_min_det_score=0.05, cls_to_det=None, other_idx=None):
    """Apply selective speed verifier probabilities to detector predictions.

    Supports both 12-class and 13-class checkpoints via cls_to_det / other_idx.
    """
    if cls_to_det is None:
        cls_to_det = CLS_TO_DET
    if other_idx is None:
        other_idx = OTHER_CLASS_IDX
    updated = []
    stats = Counter()
    for idx, p in enumerate(predictions):
        if idx not in cls_probs_by_idx or p["score"] < trigger_min_det_score:
            updated.append(p)
            continue
        probs = cls_probs_by_idx[idx]
        p_other = float(probs[other_idx])
        speed_probs = probs[:other_idx]
        best_speed_cls = int(np.argmax(speed_probs))
        best_speed_prob = float(speed_probs[best_speed_cls])
        new_det_cid = cls_to_det[best_speed_cls]

        if mode == "relabel_reject" and p_other >= tau_reject:
            stats["rejected_bg"] += 1
            continue
        req_tau = tau_10 if (tau_10 is not None and new_det_cid == SPEED_10_DET_ID) else tau_relabel
        if new_det_cid != p["category_id"] and best_speed_prob >= req_tau:
            q = dict(p)
            q["category_id"] = new_det_cid
            updated.append(q)
            stats["relabeled"] += 1
            if new_det_cid == SPEED_10_DET_ID:
                stats["relabeled_to_10"] += 1
        else:
            updated.append(p)
            stats["kept"] += 1
    return updated, stats


def eval_on_val(weights_path, pred_json=Path("reports/v2/vn_final_42/val/D/predictions.json"),
                out_dir=Path("reports/v2/speed_verifier_13_study"), dataset_root=VN_FINAL,
                arch=None):
    """Full paired val evaluation reporting BOTH 80 sign classes and 79 trained sign classes."""
    from pycocotools.coco import COCO
    from analyze_v2 import equal_fp_check, eval_at_cut
    from compare_p2 import detected, ground_truth, per_cluster
    from evaluate import build_coco_gt, extract_per_class_metrics, resolve_split_dirs, run_coco_eval

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    ckpt_arch = arch or ckpt.get("arch", "yolo11n-cls")
    num_cls = ckpt.get("num_classes", len(ckpt["class_labels"]))
    speed_ids = tuple(ckpt.get("speed_class_ids", ckpt.get("active_speed_ids", SPEED_CLASS_IDS)))
    c2d = {i: cid for i, cid in enumerate(speed_ids)}
    other_idx = len(speed_ids)

    model = build_classifier(arch=ckpt_arch, pretrained_path=None, dropout=0.0, num_classes=num_cls).eval()
    model.load_state_dict(ckpt["state_dict"])

    images_dir, labels_dir, names = resolve_split_dirs(dataset_root / "D.yaml", "val")
    paths = sorted(images_dir.iterdir())
    coco = COCO()
    coco.dataset, meta, *_ = build_coco_gt(paths, labels_dir, names)
    coco.createIndex()
    gt = ground_truth(coco)
    assert (len(paths), len(gt), gt.signs.sum(), gt.small.sum()) == (985, 2241, 2163, 321)

    manifest = pd.read_csv("data/processed/split_manifest.csv", dtype={"stem": str},
                           usecols=["split", "stem", "cluster_id"])
    clusters = manifest[manifest.split.eq("val")].set_index("stem").cluster_id.loc[[p.stem for p in paths]]
    clusters.index = [p.name for p in paths]
    counts_gt = Counter(g["category_id"] for g in coco.anns.values())
    speed50_ids = [cid for cid, nm in names.items() if "50" in nm and "speed" in nm.lower() and "end" not in nm.lower()]

    base_preds = json.loads(Path(pred_json).read_text(encoding="utf-8"))
    by_img_idx = defaultdict(list)
    for idx, p in enumerate(base_preds):
        if p["category_id"] in SPEED_TRIGGER_IDS and p["score"] >= 0.05:
            by_img_idx[p["image_id"]].append((idx, p))

    cls_probs = {}
    crop_times_275 = []
    with torch.no_grad():
        for _ in range(10):
            model(torch.zeros(1, 3, CROP_SIZE, CROP_SIZE))

    for image_id, items in by_img_idx.items():
        img_bgr = cv2.imread(str(images_dir / coco.imgs[image_id]["file_name"]))
        for idx, p in items:
            x, y, w, h = p["bbox"]
            t0 = time.perf_counter()
            crop = extract_crop(img_bgr, (x, y, x + w, y + h), margin=CROP_MARGIN, size=CROP_SIZE)
            inp = crop_to_tensor(crop).unsqueeze(0)
            with torch.no_grad():
                probs, _ = model(inp)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cls_probs[idx] = probs[0].numpy()
            if p["score"] >= 0.275:
                crop_times_275.append(dt_ms)

    timing = dict(
        arch=ckpt_arch, num_classes=num_cls,
        crops_ge_0275=len(crop_times_275), crops_ge_005=len(cls_probs),
        mean_ms_per_crop_fp32=float(np.mean(crop_times_275)) if crop_times_275 else 0.0,
        p95_ms_per_crop_fp32=float(np.percentile(crop_times_275, 95)) if crop_times_275 else 0.0,
        amortized_ms_per_val_image_fp32=float(np.sum(crop_times_275) / 985.0),
    )
    (out / "timing_fp32.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")

    configs = [("Baseline_YOLO26n", "none", 1.0, 1.0)]
    for tr in (0.50, 0.60, 0.70, 0.80):
        configs.append((f"Relabel_t{int(tr*100)}", "relabel_only", tr, 1.0))
    for tr, tj in ((0.60, 0.85), (0.60, 0.90), (0.70, 0.85), (0.70, 0.90)):
        configs.append((f"RelabelReject_r{int(tr*100)}_j{int(tj*100)}", "relabel_reject", tr, tj))

    summary_rows, diag_rows, eqfp_rows = [], [], []
    hits_275 = gt.assign(model="D", confidence=0.275)
    counts_275 = {}

    for name, mode, tr, tj in configs:
        if mode == "none":
            preds, st = base_preds, Counter()
        else:
            preds, st = apply_verifier_policy(
                base_preds, cls_probs, mode=mode, tau_relabel=tr, tau_reject=tj,
                cls_to_det=c2d, other_idx=other_idx,
            )
        _, ev = run_coco_eval(coco, preds)
        per_cls = extract_per_class_metrics(ev, names, counts_gt).set_index("class_id")
        prec = ev.eval["precision"]
        ap50_map, ap75_map = {}, {}
        for i_c, cid in enumerate(ev.params.catIds):
            p50, p75 = prec[0, :, i_c, 0, 2], prec[5, :, i_c, 0, 2]
            ap50_map[cid] = float(p50[p50 > -1].mean()) if (p50 > -1).any() else np.nan
            ap75_map[cid] = float(p75[p75 > -1].mean()) if (p75 > -1).any() else np.nan
        per_cls["AP50_calc"] = pd.Series(ap50_map)
        per_cls["AP75_calc"] = pd.Series(ap75_map)

        signs_80 = per_cls.drop(index=list(LIGHTS))
        signs_79 = signs_80.drop(index=[SPEED_10_DET_ID])
        ap50_id57 = float(per_cls.loc[SPEED_10_DET_ID, "AP50_calc"])
        ap5095_id57 = float(per_cls.loc[SPEED_10_DET_ID, "AP50_95"])

        for cut in (0.25, 0.275, 0.30):
            rows_cut, diag, fp_cls = eval_at_cut(coco, preds, names, cut)
            for r in rows_cut:
                sub = per_cls if r["scope"] == "all" else signs_80
                r.update(
                    arch=ckpt_arch, config=name, mode=mode, tau_relabel=tr, tau_reject=tj,
                    map50=float(sub["AP50_calc"].mean()),
                    map75=float(sub["AP75_calc"].mean()),
                    map50_95=float(sub["AP50_95"].mean()),
                    map50_79=float(signs_79["AP50_calc"].mean()),
                    map50_95_79=float(signs_79["AP50_95"].mean()),
                    id57_ap50=ap50_id57, id57_ap50_95=ap5095_id57,
                    relabeled_005=st["relabeled"], relabeled_to_10_005=st["relabeled_to_10"],
                    rejected_005=st["rejected_bg"],
                )
                summary_rows.append(r)
            if cut == 0.275:
                diag["config"] = name
                diag["fp_speed50"] = sum(fp_cls[cid] for cid in speed50_ids)
                diag["fp_speed10"] = int(fp_cls[SPEED_10_DET_ID])
                # Also count ID 57 TP at 0.275
                hits_now = detected(coco, preds, 0.275)
                id57_gt_ids = set(gt[gt.class_id == SPEED_10_DET_ID].index)
                diag["tp_speed10_of_19"] = len(id57_gt_ids & hits_now)
                diag_rows.append(diag)
                hits_275[name] = gt.index.isin(hits_now)
                counts_275[name] = Counter(
                    coco.imgs[p["image_id"]]["file_name"]
                    for p in preds if p["score"] >= 0.275 and p["category_id"] not in LIGHTS
                )

        eq = equal_fp_check(coco, preds, gt, fp_cap=217)
        eq["config"] = name
        eqfp_rows.append(eq)

    sum_df = pd.DataFrame(summary_rows)
    diag_df = pd.DataFrame(diag_rows).fillna(0)
    eqfp_df = pd.DataFrame(eqfp_rows)

    gframe = per_cluster(hits_275, counts_275, clusters)
    draws = np.random.default_rng(42).integers(len(gframe), size=(10000, len(gframe)))
    sums = {col: gframe[col].to_numpy()[draws].sum(axis=1) for col in gframe}
    rates = {
        name: dict(
            recall_8_16_pp=100 * sums[name + "_tp_small"] / sums["small"],
            precision_pp=100 * sums[name + "_tp"] / (sums[name + "_tp"] + sums[name + "_fp"]),
        )
        for name, *_ in configs
    }

    paired_rows = []
    small_df = hits_275[hits_275.small]
    base_m = sum_df[(sum_df.config == "Baseline_YOLO26n") & (sum_df.confidence == 0.275) & (sum_df.scope == "signs")].iloc[0]
    for name, mode, tr, tj in configs[1:]:
        a, b = small_df["Baseline_YOLO26n"], small_df[name]
        cand_m = sum_df[(sum_df.config == name) & (sum_df.confidence == 0.275) & (sum_df.scope == "signs")].iloc[0]
        r_lo, r_hi = np.percentile(rates[name]["recall_8_16_pp"] - rates["Baseline_YOLO26n"]["recall_8_16_pp"], [2.5, 97.5])
        p_lo, p_hi = np.percentile(rates[name]["precision_pp"] - rates["Baseline_YOLO26n"]["precision_pp"], [2.5, 97.5])
        paired_rows.append(dict(
            config=name, mode=mode, tau_relabel=tr, tau_reject=tj,
            gained=int((~a & b).sum()), lost=int((a & ~b).sum()),
            net=int((~a & b).sum() - (a & ~b).sum()),
            delta_recall_8_16_pp=100 * (cand_m.recall_8_16 - base_m.recall_8_16),
            ci95_recall_low=r_lo, ci95_recall_high=r_hi,
            delta_precision_pp=100 * (cand_m.precision - base_m.precision),
            ci95_precision_low=p_lo, ci95_precision_high=p_hi,
            delta_map50_80_pp=100 * (cand_m.map50 - base_m.map50),
            delta_map50_95_80_pp=100 * (cand_m.map50_95 - base_m.map50_95),
            delta_map50_79_pp=100 * (cand_m.map50_79 - base_m.map50_79),
            delta_map50_95_79_pp=100 * (cand_m.map50_95_79 - base_m.map50_95_79),
            delta_fp=int(cand_m.fp - base_m.fp),
        ))
    paired_df = pd.DataFrame(paired_rows)

    sum_df.to_csv(out / "metrics.csv", index=False)
    diag_df.to_csv(out / "diagnostics.csv", index=False)
    eqfp_df.to_csv(out / "equal_fp.csv", index=False)
    paired_df.to_csv(out / "paired.csv", index=False)

    print(f"\n=== [{ckpt_arch}] SIGNS @ 0.275 (80 vs 79 classes) ===")
    s275 = sum_df[(sum_df.confidence == 0.275) & (sum_df.scope == "signs")]
    print(s275[["config", "tp_8_16", "precision", "recall", "fp", "map50", "map50_95", "map50_79", "map50_95_79", "id57_ap50"]].to_string(index=False))
    print(f"\n=== [{ckpt_arch}] ID 57 (10 km/h) & SPEED-50 DIAGNOSTICS @ 0.275 ===")
    print(diag_df[["config", "tp_speed10_of_19", "fp_speed10", "fp_speed50", "fp_signs_total", "miss_wrong_class_to_50kmh"]].to_string(index=False))
    print(f"\n=== [{ckpt_arch}] EQUAL FP <= 217 ===")
    print(eqfp_df[["config", "threshold", "fp", "tp_8_16", "recall_8_16", "precision"]].to_string(index=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--dry-run", action="store_true", help="CPU model & gradient check (default)")
    actions.add_argument("--preview-synth", action="store_true", help="Render QCVN 41 synthetic preview grid")
    actions.add_argument("--train", action="store_true", help="Train 13-class verifier strictly on train+aug")
    actions.add_argument("--eval-val", action="store_true", help="Evaluate verifier on YOLO26n val predictions")
    parser.add_argument("--arch", choices=SUPPORTED_ARCHS, default="yolo26n-cls")
    parser.add_argument("--out", default="ckpt/v2/pytorch/speed_verifier_yolo26n_cls_13")
    parser.add_argument("--weights", default="ckpt/v2/pytorch/yolo26n_cls13.pt")
    parser.add_argument("--pred-json", default="reports/v2/vn_final_42/val/D/predictions.json")
    parser.add_argument("--eval-out", default="reports/v2/speed_verifier_13_study")
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.train:
        train_verifier(args.out, arch=args.arch, pretrained=args.pretrained,
                       epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed)
    elif args.eval_val:
        eval_on_val(args.weights, pred_json=Path(args.pred_json), out_dir=Path(args.eval_out), arch=args.arch)
    elif args.preview_synth:
        print("Saved preview:", preview_synthetic())
    else:
        print(json.dumps(dry_run(args.arch), indent=2))


if __name__ == "__main__":
    main()
