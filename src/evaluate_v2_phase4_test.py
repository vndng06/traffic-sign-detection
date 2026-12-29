"""Phase 4 V2 Step 4: Official Single-Shot Evaluation on Locked Held-Out Test Split (1,013 images).

Evaluates strictly ONCE on `data/processed/test` (1,013 images, 2,178 GT boxes, 291 scene/pHash clusters):
  - V1 Historical Baselines: `V1_YOLO26n` (FP32, OV_INT8)
  - V2 Baseline & 3 Pareto Branches across {FP32, OV_INT8, OV_INT8_MP}:
      * `yolo26n_base`  x {Solo, +Y26cls Rel70, +Y26cls RR70_90}
      * `yolo26n_sizew` x {Solo, +Y26cls Rel70, +Y26cls RR70_90}
      * `yolo26n_p2`     x {Solo, +Y26cls Rel70, +Y26cls RR70_90}
      * `yolo26n_gated_p2`     x {Solo, +Y26cls Rel70, +Y26cls RR70_90}

Reports in parallel:
  - 3 class scopes: `all_82` (0..81), `signs_80` (excluding traffic lights 54, 55),
    `signs_79` (trained sign classes, excluding 54, 55, and 57 = 10 km/h)
  - 4 reference-frame size buckets (960x544 equivalent side): `<8`, `8-<16`, `16-<32`, `>=32 px`
  - Fixed-threshold TP, FP, FN, Precision, Recall, F1, FP/image at locked V2 conf=0.275
    (and historical V1 conf=0.250)
  - Full COCO curve metrics per class scope: mAP@50, mAP@50-95, AP75, AP_S, AP_M, AP_L, AR_100, AR_small
  - Subgroup metrics: 16 long-tail classes, 20 flip-sensitive classes, street vs cropped scenes
  - 291-cluster bootstrap 95% confidence intervals (10,000 draws, seed=42) for single systems
    and paired comparisons (vs yolo26n_base, vs V1_YOLO26n, Rel70 vs RR70_90, quantization drops,
    and head-to-head Pareto candidates).

Saves all tables and SHA256SUMS into `reports/v2/phase4_test/`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["YOLO_OFFLINE"] = "true"

import cv2
import numpy as np
import pandas as pd
import psutil
import torch
from pycocotools.coco import COCO
from pycocotools.mask import iou as coco_iou

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import p2_model  # noqa: F401
import speed_verifier as sv
from augmentations import FLIP_SENSITIVE_CLASS_IDS, LONG_TAIL_CLASS_IDS
from benchmark_cpu import CPURunner, decode_detections, preprocess_bgr_frame
from benchmark_v2_phase4_cpu_video import VerifierRunner, check_power_state
from build_v2_dataset import LIGHTS
from evaluate import build_coco_gt, extract_per_class_metrics, resolve_split_dirs, run_coco_eval
from export_quantize import file_size_mb
from inference_pipeline import load_export_manifest

BUCKETS = ("lt8", "8_16", "16_32", "ge32")


def match(gt, pred):
    """Pair true positives first; pair residual overlaps only to diagnose class errors."""
    pred = sorted(pred, key=lambda p: -p["score"])
    overlaps = coco_iou([p["bbox"] for p in pred], [g["bbox"] for g in gt], [0] * len(gt))
    available = set(range(len(gt)))
    assigned = {}
    for same in (True, False):
        for j, p in enumerate(pred):
            if j in assigned:
                continue
            candidates = [
                i for i in sorted(available)
                if overlaps[j, i] >= 0.5 and (not same or gt[i]["category_id"] == p["category_id"])
            ]
            if candidates:
                best = max(candidates, key=lambda i: overlaps[j, i])
                available.remove(best)
                assigned[j] = best
    for j, p in enumerate(pred):
        yield gt[assigned[j]] if j in assigned else None, p
    for i in sorted(available):
        yield gt[i], None


def prf_metrics(tp, fp, fn):
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=(tp / (tp + fp)) if (tp + fp) else np.nan,
        recall=(tp / (tp + fn)) if (tp + fn) else np.nan,
        f1=(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else np.nan,
    )

ROOT = _SRC_DIR.parent
DATA_YAML_V1 = ROOT / "data" / "processed" / "data.yaml"
SPLIT_MANIFEST = ROOT / "data" / "processed" / "split_manifest.csv"
MANIFEST_V2 = ROOT / "ckpt" / "v2" / "openvino" / "export_manifest.json"
MANIFEST_V1 = ROOT / "ckpt" / "v1" / "openvino" / "export_manifest.json"
OUT_DIR = ROOT / "reports" / "v2" / "phase4_test"
PREDS_DIR = OUT_DIR / "raw_detector_preds"
PER_CLS_DIR = OUT_DIR / "per_class"

ALL_82_IDS = frozenset(range(82))
SIGNS_80_IDS = frozenset(i for i in range(82) if i not in LIGHTS)
SIGNS_79_IDS = frozenset(i for i in SIGNS_80_IDS if i != sv.SPEED_10_DET_ID)
SCOPES: tuple[tuple[str, frozenset[int]], ...] = (
    ("all_82", ALL_82_IDS),
    ("signs_80", SIGNS_80_IDS),
    ("signs_79", SIGNS_79_IDS),
)
THRESHOLDS = (0.275, 0.25)
DETECTORS_V2 = ("yolo26n_base", "yolo26n_sizew", "yolo26n_p2", "yolo26n_gated_p2")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_detector_and_score_verifier(
    det_label: str,
    fmt_code: str,
    runner_level: str,
    det_artifact: Path,
    ver_runner: VerifierRunner | None,
    img_paths: list[Path],
    img_meta: dict[int, dict[str, Any]],
    imgsz: int = 640,
) -> tuple[list[dict[str, Any]], dict[int, np.ndarray], dict[str, Any]]:
    """Run 1 pass of detector + selective verifier across all 1,013 test images.

    Uses true original image coordinates `(ox1, oy1, ox2, oy2)` on `img_bgr` for 128x128 crops,
    and scales boxes by `eval_scale` for COCO evaluation parity (`eval_imgsz=640`).
    Also profiles pure-CPU synchronous latency on the first 500 test frames (matching V1 protocol)
    and across all 1,013 test frames.
    """
    pwr0 = check_power_state()
    runner = CPURunner(runner_level, det_artifact, "images", True)
    det_mb = file_size_mb(det_artifact)

    # Warmup on first 20 images
    for p in img_paths[:20]:
        bgr = cv2.imread(str(p))
        t_in, sc, px, py = preprocess_bgr_frame(bgr, imgsz=imgsz)
        raw = runner.infer(t_in)
        _ = decode_detections(raw, True, sc, px, py, bgr.shape[1], bgr.shape[0], 0.275)
    if ver_runner is not None:
        ver_runner.warmup(20)

    detections: list[dict[str, Any]] = []
    ver_probs_by_idx: dict[int, np.ndarray] = {}

    det_ms_all: list[float] = []
    ver_ms_275_all: list[float] = []
    crops_275 = 0
    imgs_trig_275 = 0
    crops_005 = 0

    for img_id, img_p in enumerate(img_paths, start=1):
        img_bgr = cv2.imread(str(img_p))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read test image: {img_p}")
        h0, w0 = img_bgr.shape[:2]
        eval_scale = float(img_meta[img_id]["scale"])

        t0 = time.perf_counter()
        t_in, sc, px, py = preprocess_bgr_frame(img_bgr, imgsz=imgsz)
        raw = runner.infer(t_in)
        xyxy, scores, cls_ids = decode_detections(
            raw, True, sc, px, py, w0, h0, conf_thres=0.001, iou_thres=0.60, max_det=300
        )
        t1 = time.perf_counter()
        det_ms_all.append((t1 - t0) * 1000.0)

        img_det_indices: list[tuple[int, tuple[float, float, float, float], float, int]] = []
        for (ox1, oy1, ox2, oy2), sc_val, cid in zip(xyxy, scores, cls_ids):
            ex1 = float(ox1) * eval_scale
            ey1 = float(oy1) * eval_scale
            ew = max(0.0, float(ox2 - ox1) * eval_scale)
            eh = max(0.0, float(oy2 - oy1) * eval_scale)
            if ew <= 0.0 or eh <= 0.0:
                continue
            g_idx = len(detections)
            cid_int = int(cid)
            sc_f = float(sc_val)
            detections.append(
                {
                    "image_id": img_id,
                    "category_id": cid_int,
                    "bbox": [ex1, ey1, ew, eh],
                    "score": sc_f,
                }
            )
            img_det_indices.append((g_idx, (float(ox1), float(oy1), float(ox2), float(oy2)), sc_f, cid_int))

        if ver_runner is not None:
            # Time verifier at operating threshold >= 0.275
            tv0 = time.perf_counter()
            c_here = 0
            for g_idx, orig_box, sc_f, cid_int in img_det_indices:
                if cid_int in sv.SPEED_TRIGGER_IDS and sc_f >= 0.275:
                    crop = sv.extract_crop(img_bgr, orig_box, margin=sv.CROP_MARGIN, size=sv.CROP_SIZE)
                    c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    c_ten = np.ascontiguousarray(c_rgb.transpose(2, 0, 1), dtype=np.float32)[None, ...] / 255.0
                    ver_probs_by_idx[g_idx] = ver_runner.infer_crop_nchw(c_ten)
                    c_here += 1
                    crops_005 += 1
            tv1 = time.perf_counter()
            ver_ms_275_all.append((tv1 - tv0) * 1000.0)
            if c_here > 0:
                imgs_trig_275 += 1
                crops_275 += c_here

            # Score [0.05, 0.275) speed proposals untimed for full COCO mAP curve parity
            for g_idx, orig_box, sc_f, cid_int in img_det_indices:
                if g_idx not in ver_probs_by_idx and cid_int in sv.SPEED_TRIGGER_IDS and sc_f >= 0.05:
                    crop = sv.extract_crop(img_bgr, orig_box, margin=sv.CROP_MARGIN, size=sv.CROP_SIZE)
                    c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    c_ten = np.ascontiguousarray(c_rgb.transpose(2, 0, 1), dtype=np.float32)[None, ...] / 255.0
                    ver_probs_by_idx[g_idx] = ver_runner.infer_crop_nchw(c_ten)
                    crops_005 += 1
        else:
            ver_ms_275_all.append(0.0)

    del runner
    pwr1 = check_power_state()

    det_arr = np.array(det_ms_all, dtype=np.float64)
    ver_arr = np.array(ver_ms_275_all, dtype=np.float64)
    tot_arr = det_arr + ver_arr
    det_500 = det_arr[:500]
    tot_500 = tot_arr[:500]

    timing = {
        "detector": det_label,
        "format": fmt_code,
        "det_size_mb": round(det_mb, 2),
        "tot_size_mb": round(det_mb + (ver_runner.size_mb if ver_runner else 0.0), 2),
        "test500_det_mean_ms": round(float(det_500.mean()), 3),
        "test500_det_p50_ms": round(float(np.percentile(det_500, 50)), 3),
        "test500_det_p95_ms": round(float(np.percentile(det_500, 95)), 3),
        "test500_det_fps": round(float(1000.0 / det_500.mean()), 2),
        "test500_tot_mean_ms": round(float(tot_500.mean()), 3),
        "test500_tot_p50_ms": round(float(np.percentile(tot_500, 50)), 3),
        "test500_tot_p95_ms": round(float(np.percentile(tot_500, 95)), 3),
        "test500_tot_fps": round(float(1000.0 / tot_500.mean()), 2),
        "test1013_det_mean_ms": round(float(det_arr.mean()), 3),
        "test1013_det_p50_ms": round(float(np.percentile(det_arr, 50)), 3),
        "test1013_det_p95_ms": round(float(np.percentile(det_arr, 95)), 3),
        "test1013_det_fps": round(float(1000.0 / det_arr.mean()), 2),
        "test1013_ver_amortized_ms": round(float(ver_arr.mean()), 3),
        "test1013_ver_per_crop_ms": round(float(ver_arr.sum() / max(1, crops_275)), 3),
        "test1013_tot_mean_ms": round(float(tot_arr.mean()), 3),
        "test1013_tot_p50_ms": round(float(np.percentile(tot_arr, 50)), 3),
        "test1013_tot_p95_ms": round(float(np.percentile(tot_arr, 95)), 3),
        "test1013_tot_fps": round(float(1000.0 / tot_arr.mean()), 2),
        "imgs_triggered_275": imgs_trig_275,
        "crops_275": crops_275,
        "crops_005": crops_005,
        "power_plugged": pwr0["power_plugged"] and pwr1["power_plugged"],
    }
    return detections, ver_probs_by_idx, timing


def coco_scope_metrics(ce: Any, scope_ids: frozenset[int]) -> dict[str, float]:
    """Extract exact COCO AP/AR metrics restricted to `scope_ids` from an 82-class COCOeval object."""
    if ce is None or ce.eval is None:
        return {k: 0.0 for k in ("mAP50", "mAP50_95", "AP75", "AP_S", "AP_M", "AP_L", "AR_100", "AR_small")}
    prec = ce.eval["precision"]  # [T, R, K, A, M]
    rec = ce.eval["recall"]      # [T, K, A, M]
    k_idx = [i for i, cid in enumerate(ce.params.catIds) if int(cid) in scope_ids]

    def _m(arr: np.ndarray) -> float:
        valid = arr[arr > -1]
        return float(np.mean(valid)) if valid.size > 0 else float("nan")

    return {
        "mAP50_95": _m(prec[:, :, k_idx, 0, 2]),
        "mAP50": _m(prec[0, :, k_idx, 0, 2]),
        "AP75": _m(prec[5, :, k_idx, 0, 2]),
        "AP_S": _m(prec[:, :, k_idx, 1, 2]),
        "AP_M": _m(prec[:, :, k_idx, 2, 2]),
        "AP_L": _m(prec[:, :, k_idx, 3, 2]),
        "AR_100": _m(rec[:, k_idx, 0, 2]),
        "AR_small": _m(rec[:, k_idx, 1, 2]),
    }


def evaluate_fixed_threshold_all_scopes(
    coco: COCO,
    preds: list[dict[str, Any]],
    names: dict[int, str],
    cut: float,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, dict[int, bool]], dict[str, dict[str, int]]]:
    """Evaluate TP/FP/FN, PRF, 4 size buckets (<8, 8-<16, 16-<32, >=32 px), diagnostics,
    and per-GT hit masks + per-image FP counts for cluster bootstrap across all 3 scopes.
    """
    by_img = defaultdict(list)
    by_img_all = defaultdict(list)
    for p in preds:
        by_img_all[p["image_id"]].append(p)
        if p["score"] >= cut:
            by_img[p["image_id"]].append(p)

    speed50_ids = {
        cid for cid, nm in names.items()
        if "50" in nm and "speed" in nm.lower() and "end" not in nm.lower()
    }

    scope_counts = {sc_name: Counter() for sc_name, _ in SCOPES}
    bucket_tp = {sc_name: Counter() for sc_name, _ in SCOPES}
    bucket_gt = {sc_name: Counter() for sc_name, _ in SCOPES}
    small_ious = {sc_name: [] for sc_name, _ in SCOPES}
    gt_hits = {sc_name: {} for sc_name, _ in SCOPES}
    img_fp_counts = {sc_name: Counter() for sc_name, _ in SCOPES}

    # Per-class TP/FN for macro-recall (long-tail & flip-sensitive)
    cls_tp = Counter()
    cls_gt = Counter()

    diag = Counter()
    fp_cls_signs = Counter()

    for img_id, im in coco.imgs.items():
        fname = im["file_name"]
        scale_960 = min(960.0 / im["width"], 544.0 / im["height"])
        gts = coco.imgToAnns[img_id]
        pr_cut = by_img[img_id]
        pr_all = by_img_all[img_id]

        gt_boxes = [g["bbox"] for g in gts]
        cut_boxes = [p["bbox"] for p in pr_cut]
        all_boxes = [p["bbox"] for p in pr_all]
        iou_cut_gt = (
            coco_iou(cut_boxes, gt_boxes, [0] * len(gt_boxes))
            if (cut_boxes and gt_boxes)
            else np.zeros((len(cut_boxes), len(gt_boxes)))
        )
        iou_all_gt = (
            coco_iou(all_boxes, gt_boxes, [0] * len(gt_boxes))
            if (all_boxes and gt_boxes)
            else np.zeros((len(all_boxes), len(gt_boxes)))
        )
        gt_idx_by_id = {g["id"]: i for i, g in enumerate(gts)}
        pred_idx_by_obj = {id(p): j for j, p in enumerate(pr_cut)}

        for g, p in match(gts, pr_cut):
            correct = g is not None and p is not None and g["category_id"] == p["category_id"]
            if g is not None:
                cls_gt[g["category_id"]] += 1
                if correct:
                    cls_tp[g["category_id"]] += 1

            for sc_name, sc_ids in SCOPES:
                g_in = g is not None and g["category_id"] in sc_ids
                p_in = p is not None and p["category_id"] in sc_ids
                if g_in:
                    side = math.sqrt(g["area"]) * scale_960
                    b = BUCKETS[sum(side >= edge for edge in (8, 16, 32))]
                    bucket_gt[sc_name][b] += 1
                    gt_hits[sc_name][g["id"]] = bool(correct)
                    if correct:
                        scope_counts[sc_name]["tp"] += 1
                        bucket_tp[sc_name][b] += 1
                        if b == "8_16":
                            gi = gt_idx_by_id[g["id"]]
                            pj = pred_idx_by_obj[id(p)]
                            small_ious[sc_name].append(float(iou_cut_gt[pj, gi]))
                    else:
                        scope_counts[sc_name]["fn"] += 1
                        if sc_name == "signs_80" and b == "8_16":
                            diag["missed_small_total"] += 1
                            gi = gt_idx_by_id[g["id"]]
                            if p is not None and g["category_id"] != p["category_id"]:
                                diag["miss_wrong_class"] += 1
                                if p["category_id"] in speed50_ids:
                                    diag["miss_wrong_class_to_50kmh"] += 1
                            else:
                                same_cls_low = [
                                    iou_all_gt[k, gi]
                                    for k, pa in enumerate(pr_all)
                                    if pa["category_id"] == g["category_id"] and pa["score"] < cut
                                ]
                                if same_cls_low and max(same_cls_low) >= 0.5:
                                    diag["miss_low_conf_iou_ge_0.5"] += 1
                                else:
                                    diag["miss_no_box"] += 1

                if p_in and not correct:
                    scope_counts[sc_name]["fp"] += 1
                    img_fp_counts[sc_name][fname] += 1
                    if sc_name == "signs_80":
                        fp_cls_signs[p["category_id"]] += 1
                        diag["fp_signs_total"] += 1
                        pj = pred_idx_by_obj[id(p)]
                        if len(gt_boxes) == 0 or float(iou_cut_gt[pj].max()) < 0.1:
                            diag["fp_far_from_gt"] += 1
                        elif any(
                            gts[i]["category_id"] == p["category_id"] and iou_cut_gt[pj, i] >= 0.5
                            for i in range(len(gts))
                        ):
                            diag["fp_duplicate_same_class"] += 1

    diag["fp_speed50"] = sum(fp_cls_signs[cid] for cid in speed50_ids)
    diag["fp_speed10"] = fp_cls_signs.get(sv.SPEED_10_DET_ID, 0)

    lt_recalls = [cls_tp[c] / cls_gt[c] for c in LONG_TAIL_CLASS_IDS if cls_gt[c] > 0]
    fs_recalls = [cls_tp[c] / cls_gt[c] for c in FLIP_SENSITIVE_CLASS_IDS if cls_gt[c] > 0]
    macro_lt_rec = float(np.mean(lt_recalls)) if lt_recalls else float("nan")
    macro_fs_rec = float(np.mean(fs_recalls)) if fs_recalls else float("nan")

    n_imgs = len(coco.imgs)
    out_by_scope: dict[str, dict[str, Any]] = {}
    for sc_name, _ in SCOPES:
        c = scope_counts[sc_name]
        m = prf_metrics(c["tp"], c["fp"], c["fn"])
        row: dict[str, Any] = {
            "confidence": cut,
            "scope": sc_name,
            "images": n_imgs,
            "gt_total": c["tp"] + c["fn"],
            "tp": c["tp"],
            "fp": c["fp"],
            "fn": c["fn"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "fp_per_image": c["fp"] / n_imgs,
            "macro_recall_long_tail_16": macro_lt_rec if sc_name == "all_82" else float("nan"),
            "macro_recall_flip_sens_20": macro_fs_rec if sc_name == "all_82" else float("nan"),
        }
        for b in BUCKETS:
            tp_b = bucket_tp[sc_name][b]
            gt_b = bucket_gt[sc_name][b]
            row[f"gt_{b}"] = gt_b
            row[f"tp_{b}"] = tp_b
            row[f"recall_{b}"] = tp_b / gt_b if gt_b > 0 else float("nan")
        row["median_iou_8_16"] = (
            float(np.median(small_ious[sc_name])) if small_ious[sc_name] else float("nan")
        )
        out_by_scope[sc_name] = row

    return out_by_scope, dict(diag), gt_hits, img_fp_counts


def build_gt_table(coco: COCO) -> pd.DataFrame:
    rows = []
    for g in coco.anns.values():
        im = coco.imgs[g["image_id"]]
        side = math.sqrt(g["area"]) * min(960.0 / im["width"], 544.0 / im["height"])
        b = BUCKETS[sum(side >= edge for edge in (8, 16, 32))]
        cid = int(g["category_id"])
        rows.append(
            {
                "gt_id": int(g["id"]),
                "image": im["file_name"],
                "class_id": cid,
                "bucket": b,
                "in_all_82": True,
                "in_signs_80": cid in SIGNS_80_IDS,
                "in_signs_79": cid in SIGNS_79_IDS,
            }
        )
    return pd.DataFrame(rows).set_index("gt_id")


def run_cluster_bootstrap(
    gt_df: pd.DataFrame,
    clusters: pd.Series,
    sys_names: list[str],
    hits_store: dict[tuple[float, str, str], dict[int, bool]],
    fp_store: dict[tuple[float, str, str], dict[str, int]],
    metrics_lookup: dict[tuple[str, float, str], dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 291-cluster 95% bootstrap CIs (single-system & paired) across cuts and scopes."""
    n_clusters = clusters.nunique()
    rng = np.random.default_rng(seed)
    draws = rng.integers(n_clusters, size=(n_boot, n_clusters))

    single_rows: list[dict[str, Any]] = []
    # Store bootstrap sample arrays for paired comparisons
    boot_arrays: dict[tuple[float, str, str], dict[str, np.ndarray]] = {}

    for cut in THRESHOLDS:
        for sc_name, _ in SCOPES:
            sub_gt = gt_df[gt_df[f"in_{sc_name}"]].copy()
            img_frame = pd.DataFrame(index=clusters.index)
            img_frame["cluster"] = clusters
            img_frame["images"] = 1
            img_frame["gt"] = sub_gt.groupby("image").size()
            for b in BUCKETS:
                img_frame[f"gt_{b}"] = sub_gt[sub_gt["bucket"] == b].groupby("image").size()

            for sname in sys_names:
                hmap = hits_store[(cut, sc_name, sname)]
                hit_series = sub_gt.index.map(lambda gid: int(hmap.get(gid, False)))
                sub_gt_hit = pd.Series(hit_series, index=sub_gt.index)
                img_frame[f"{sname}_tp"] = sub_gt_hit.groupby(sub_gt["image"]).sum()
                for b in BUCKETS:
                    mask_b = sub_gt["bucket"] == b
                    img_frame[f"{sname}_tp_{b}"] = sub_gt_hit[mask_b].groupby(sub_gt.loc[mask_b, "image"]).sum()
                fpmap = fp_store[(cut, sc_name, sname)]
                img_frame[f"{sname}_fp"] = img_frame.index.map(lambda fn: int(fpmap.get(fn, 0)))

            cframe = img_frame.fillna(0).astype(int).groupby("cluster").sum()
            assert len(cframe) == n_clusters
            sums = {col: cframe[col].to_numpy()[draws].sum(axis=1) for col in cframe.columns}

            for sname in sys_names:
                tp = sums[f"{sname}_tp"]
                fp = sums[f"{sname}_fp"]
                gt_tot = np.maximum(1, sums["gt"])
                prec = 100.0 * tp / np.maximum(1, tp + fp)
                rec = 100.0 * tp / gt_tot
                f1 = 200.0 * tp / np.maximum(1, 2 * tp + fp + (sums["gt"] - tp))
                fppi = fp / np.maximum(1, sums["images"])
                rec_8_16 = 100.0 * sums[f"{sname}_tp_8_16"] / np.maximum(1, sums["gt_8_16"])
                rec_16_32 = 100.0 * sums[f"{sname}_tp_16_32"] / np.maximum(1, sums["gt_16_32"])
                rec_ge32 = 100.0 * sums[f"{sname}_tp_ge32"] / np.maximum(1, sums["gt_ge32"])

                arrs = {
                    "recall_8_16_pp": rec_8_16,
                    "recall_16_32_pp": rec_16_32,
                    "recall_ge32_pp": rec_ge32,
                    "recall_pp": rec,
                    "precision_pp": prec,
                    "f1_pp": f1,
                    "fp_per_image": fppi,
                }
                boot_arrays[(cut, sc_name, sname)] = arrs

                pt = metrics_lookup[(sname, cut, sc_name)]
                single_rows.append(
                    {
                        "system": sname,
                        "confidence": cut,
                        "scope": sc_name,
                        "clusters": n_clusters,
                        "recall_8_16_pp": round(100.0 * pt["recall_8_16"], 3),
                        "recall_8_16_ci95_low": round(float(np.percentile(rec_8_16, 2.5)), 3),
                        "recall_8_16_ci95_high": round(float(np.percentile(rec_8_16, 97.5)), 3),
                        "precision_pp": round(100.0 * pt["precision"], 3),
                        "precision_ci95_low": round(float(np.percentile(prec, 2.5)), 3),
                        "precision_ci95_high": round(float(np.percentile(prec, 97.5)), 3),
                        "recall_pp": round(100.0 * pt["recall"], 3),
                        "recall_ci95_low": round(float(np.percentile(rec, 2.5)), 3),
                        "recall_ci95_high": round(float(np.percentile(rec, 97.5)), 3),
                        "f1_pp": round(100.0 * pt["f1"], 3),
                        "f1_ci95_low": round(float(np.percentile(f1, 2.5)), 3),
                        "f1_ci95_high": round(float(np.percentile(f1, 97.5)), 3),
                        "fp_per_image": round(float(pt["fp_per_image"]), 4),
                        "fp_per_image_ci95_low": round(float(np.percentile(fppi, 2.5)), 4),
                        "fp_per_image_ci95_high": round(float(np.percentile(fppi, 97.5)), 4),
                    }
                )

    # Construct comprehensive paired comparisons
    pair_specs: list[tuple[str, float, str, float]] = []
    # 1) At V2 locked threshold 0.275: yolo26n_base (same format & FP32) vs all V2 systems
    for fmt in ("FP32", "OV_INT8", "OV_INT8_MP"):
        base_solo = f"yolo26n_base_{fmt}_Solo"
        for det in DETECTORS_V2:
            for pol in ("Solo", "Rel70", "RR70_90"):
                cand = f"{det}_{fmt}_{pol}"
                if cand != base_solo:
                    pair_specs.append((base_solo, 0.275, cand, 0.275))
            # Verifier policy ablation on same detector & format
            pair_specs.append((f"{det}_{fmt}_Solo", 0.275, f"{det}_{fmt}_Rel70", 0.275))
            pair_specs.append((f"{det}_{fmt}_Rel70", 0.275, f"{det}_{fmt}_RR70_90", 0.275))
            pair_specs.append((f"{det}_{fmt}_Solo", 0.275, f"{det}_{fmt}_RR70_90", 0.275))
        # Head-to-head among the 3 Pareto candidates in RR70_90
        pair_specs.append((f"yolo26n_sizew_{fmt}_RR70_90", 0.275, f"yolo26n_p2_{fmt}_RR70_90", 0.275))
        pair_specs.append((f"yolo26n_sizew_{fmt}_RR70_90", 0.275, f"yolo26n_gated_p2_{fmt}_RR70_90", 0.275))
        pair_specs.append((f"yolo26n_p2_{fmt}_RR70_90", 0.275, f"yolo26n_gated_p2_{fmt}_RR70_90", 0.275))

    # 2) Quantization impact: FP32 vs OV_INT8 vs OV_INT8_MP for Base Solo and the 3 Pareto RR70_90 systems
    for det, pol in (
        ("yolo26n_base", "Solo"),
        ("yolo26n_base", "RR70_90"),
        ("yolo26n_sizew", "RR70_90"),
        ("yolo26n_p2", "RR70_90"),
        ("yolo26n_gated_p2", "RR70_90"),
    ):
        pair_specs.append((f"{det}_FP32_{pol}", 0.275, f"{det}_OV_INT8_{pol}", 0.275))
        pair_specs.append((f"{det}_FP32_{pol}", 0.275, f"{det}_OV_INT8_MP_{pol}", 0.275))
        pair_specs.append((f"{det}_OV_INT8_{pol}", 0.275, f"{det}_OV_INT8_MP_{pol}", 0.275))

    # 3) Direct comparisons vs V1 historical milestone:
    #    (a) Each at its own locked operating threshold (V1 @ 0.25 vs V2 @ 0.275)
    #    (b) Same-threshold @ 0.25 and @ 0.275
    for v1_fmt, v2_fmts in (("FP32", ("FP32",)), ("OV_INT8", ("OV_INT8", "OV_INT8_MP"))):
        v1_sys = f"V1_YOLO26n_{v1_fmt}_Solo"
        for v2_fmt in v2_fmts:
            for det, pol in (
                ("yolo26n_base", "Solo"),
                ("yolo26n_base", "RR70_90"),
                ("yolo26n_sizew", "RR70_90"),
                ("yolo26n_p2", "RR70_90"),
                ("yolo26n_gated_p2", "RR70_90"),
            ):
                v2_sys = f"{det}_{v2_fmt}_{pol}"
                pair_specs.append((v1_sys, 0.25, v2_sys, 0.275))
                pair_specs.append((v1_sys, 0.25, v2_sys, 0.25))
                pair_specs.append((v1_sys, 0.275, v2_sys, 0.275))

    # Deduplicate pair_specs preserving order
    seen_pairs = set()
    unique_pairs = []
    for sp in pair_specs:
        if sp not in seen_pairs:
            seen_pairs.add(sp)
            unique_pairs.append(sp)

    paired_rows: list[dict[str, Any]] = []
    for sc_name, _ in SCOPES:
        small_gt_ids = gt_df[gt_df[f"in_{sc_name}"] & (gt_df["bucket"] == "8_16")].index.tolist()
        for ref_sys, ref_cut, cand_sys, cand_cut in unique_pairs:
            rm = metrics_lookup[(ref_sys, ref_cut, sc_name)]
            cm = metrics_lookup[(cand_sys, cand_cut, sc_name)]
            ra = boot_arrays[(ref_cut, sc_name, ref_sys)]
            ca = boot_arrays[(cand_cut, sc_name, cand_sys)]

            rh = hits_store[(ref_cut, sc_name, ref_sys)]
            ch = hits_store[(cand_cut, sc_name, cand_sys)]
            gained = sum(1 for gid in small_gt_ids if (not rh.get(gid, False)) and ch.get(gid, False))
            lost = sum(1 for gid in small_gt_ids if rh.get(gid, False) and (not ch.get(gid, False)))

            dr_lo, dr_hi = np.percentile(ca["recall_8_16_pp"] - ra["recall_8_16_pp"], [2.5, 97.5])
            dp_lo, dp_hi = np.percentile(ca["precision_pp"] - ra["precision_pp"], [2.5, 97.5])
            df1_lo, df1_hi = np.percentile(ca["f1_pp"] - ra["f1_pp"], [2.5, 97.5])
            drec_lo, drec_hi = np.percentile(ca["recall_pp"] - ra["recall_pp"], [2.5, 97.5])
            dfp_lo, dfp_hi = np.percentile(ca["fp_per_image"] - ra["fp_per_image"], [2.5, 97.5])

            paired_rows.append(
                {
                    "scope": sc_name,
                    "reference": ref_sys,
                    "ref_conf": ref_cut,
                    "candidate": cand_sys,
                    "cand_conf": cand_cut,
                    "small_8_16_gained": gained,
                    "small_8_16_lost": lost,
                    "small_8_16_net": gained - lost,
                    "delta_recall_8_16_pp": round(100.0 * (cm["recall_8_16"] - rm["recall_8_16"]), 3),
                    "ci95_recall_8_16_low": round(float(dr_lo), 3),
                    "ci95_recall_8_16_high": round(float(dr_hi), 3),
                    "delta_precision_pp": round(100.0 * (cm["precision"] - rm["precision"]), 3),
                    "ci95_precision_low": round(float(dp_lo), 3),
                    "ci95_precision_high": round(float(dp_hi), 3),
                    "delta_recall_pp": round(100.0 * (cm["recall"] - rm["recall"]), 3),
                    "ci95_recall_low": round(float(drec_lo), 3),
                    "ci95_recall_high": round(float(drec_hi), 3),
                    "delta_f1_pp": round(100.0 * (cm["f1"] - rm["f1"]), 3),
                    "ci95_f1_low": round(float(df1_lo), 3),
                    "ci95_f1_high": round(float(df1_hi), 3),
                    "delta_fp": int(cm["fp"] - rm["fp"]),
                    "delta_fp_per_image": round(float(cm["fp_per_image"] - rm["fp_per_image"]), 4),
                    "ci95_fp_per_image_low": round(float(dfp_lo), 4),
                    "ci95_fp_per_image_high": round(float(dfp_hi), 4),
                    "delta_map50_pp": round(100.0 * (cm["mAP50"] - rm["mAP50"]), 3),
                    "delta_map50_95_pp": round(100.0 * (cm["mAP50_95"] - rm["mAP50_95"]), 3),
                    "delta_ap_s_pp": round(100.0 * (cm["AP_S"] - rm["AP_S"]), 3),
                }
            )

    return pd.DataFrame(single_rows), pd.DataFrame(paired_rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    PER_CLS_DIR.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    mf_v2 = load_export_manifest(MANIFEST_V2)
    mf_v1 = load_export_manifest(MANIFEST_V1)

    print("[STEP 4] Loading held-out test split (1,013 images) from data/processed/data.yaml...", flush=True)
    img_dir, lbl_dir, names = resolve_split_dirs(DATA_YAML_V1, "test")
    img_paths = sorted(img_dir.iterdir())
    if len(img_paths) != 1013:
        raise ValueError(f"Expected 1,013 test images, found {len(img_paths)}")

    coco = COCO()
    coco.dataset, img_meta, street_ids, cropped_ids = build_coco_gt(img_paths, lbl_dir, names)
    coco.createIndex()
    gt_counts = Counter(g["category_id"] for g in coco.anns.values())
    if len(coco.anns) != 2178:
        raise ValueError(f"Expected 2,178 test GT boxes, found {len(coco.anns)}")

    sm = pd.read_csv(SPLIT_MANIFEST, dtype={"stem": str}, usecols=["split", "stem", "cluster_id"])
    clusters = sm[sm["split"] == "test"].set_index("stem")["cluster_id"].loc[[p.stem for p in img_paths]]
    clusters.index = [p.name for p in img_paths]
    if clusters.isna().any():
        raise ValueError("Missing cluster_id for one or more test images!")

    gt_df = build_gt_table(coco)
    gt_summary = {
        "test_images": len(img_paths),
        "test_clusters": int(clusters.nunique()),
        "street_images": len(street_ids),
        "cropped_images": len(cropped_ids),
        "total_boxes_82": int(len(gt_df)),
        "traffic_light_boxes_54_55": int((~gt_df["in_signs_80"]).sum()),
        "sign_boxes_80": int(gt_df["in_signs_80"].sum()),
        "id57_speed10_boxes": int((gt_df["class_id"] == sv.SPEED_10_DET_ID).sum()),
        "trained_sign_boxes_79": int(gt_df["in_signs_79"].sum()),
        "classes_present_82": int(gt_df["class_id"].nunique()),
        "classes_present_80": int(gt_df[gt_df["in_signs_80"]]["class_id"].nunique()),
        "classes_present_79": int(gt_df[gt_df["in_signs_79"]]["class_id"].nunique()),
        "buckets_signs_80": {
            b: int((gt_df["in_signs_80"] & (gt_df["bucket"] == b)).sum()) for b in BUCKETS
        },
        "buckets_all_82": {b: int((gt_df["bucket"] == b).sum()) for b in BUCKETS},
        "buckets_signs_79": {
            b: int((gt_df["in_signs_79"] & (gt_df["bucket"] == b)).sum()) for b in BUCKETS
        },
    }
    (OUT_DIR / "test_split_ground_truth_summary.json").write_text(
        json.dumps(gt_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("  -> Test GT summary:", json.dumps(gt_summary), flush=True)

    cls_pt_path = Path(mf_v2["yolo26n_cls13"]["artifacts"]["pytorch_fp32"]["path"])
    cls_ov_path = Path(mf_v2["yolo26n_cls13"]["artifacts"]["openvino_fp16"]["path"])
    ver_pt = VerifierRunner("pytorch_fp32", cls_pt_path)
    ver_ov = VerifierRunner("openvino_fp16", cls_ov_path)

    # Run 14 raw detector passes (2 V1 + 12 V2) and build 38 system prediction lists
    systems: list[tuple[str, str, str, str, list[dict[str, Any]], dict[str, int]]] = []
    timing_rows: list[dict[str, Any]] = []

    v1_pt = Path(mf_v1["yolo26n"]["artifacts"]["pytorch_fp32"]["path"])
    v1_ov = Path(mf_v1["yolo26n"]["artifacts"]["openvino_int8"]["path"])
    for fmt_code, r_lvl, art_p in (("FP32", "pytorch_fp32", v1_pt), ("OV_INT8", "openvino_int8", v1_ov)):
        print(f"\n[INFER TEST] V1_YOLO26n [{fmt_code}]...", flush=True)
        dets, _, t_info = run_detector_and_score_verifier(
            "V1_YOLO26n", fmt_code, r_lvl, art_p, None, img_paths, img_meta
        )
        timing_rows.append(t_info)
        (PREDS_DIR / f"V1_YOLO26n_{fmt_code}_Solo.json").write_text(json.dumps(dets), encoding="utf-8")
        systems.append((f"V1_YOLO26n_{fmt_code}_Solo", "V1_YOLO26n", fmt_code, "Solo", dets, {}))

    for det_name in DETECTORS_V2:
        arts = mf_v2[det_name]["artifacts"]
        for fmt_code, r_lvl, art_key, ver_r in (
            ("FP32", "pytorch_fp32", "pytorch_fp32", ver_pt),
            ("OV_INT8", "openvino_int8", "openvino_int8", ver_ov),
            ("OV_INT8_MP", "openvino_int8_mp", "openvino_int8_mp", ver_ov),
        ):
            print(f"\n[INFER TEST] {det_name} [{fmt_code}] + selective YOLO26n-cls...", flush=True)
            dets, probs_by_idx, t_info = run_detector_and_score_verifier(
                det_name, fmt_code, r_lvl, Path(arts[art_key]["path"]), ver_r, img_paths, img_meta
            )
            timing_rows.append(t_info)
            (PREDS_DIR / f"{det_name}_{fmt_code}_Solo.json").write_text(json.dumps(dets), encoding="utf-8")

            # Count operating-threshold (>=0.275) verifier actions explicitly
            probs_275 = {idx: pr for idx, pr in probs_by_idx.items() if dets[idx]["score"] >= 0.275}
            _, st_rel_275 = sv.apply_verifier_policy(dets, probs_275, "relabel_only", 0.70, 1.0)
            _, st_rr_275 = sv.apply_verifier_policy(dets, probs_275, "relabel_reject", 0.70, 0.90)

            preds_rel70, st_rel_all = sv.apply_verifier_policy(dets, probs_by_idx, "relabel_only", 0.70, 1.0)
            preds_rr70_90, st_rr_all = sv.apply_verifier_policy(dets, probs_by_idx, "relabel_reject", 0.70, 0.90)

            systems.append((f"{det_name}_{fmt_code}_Solo", det_name, fmt_code, "Solo", dets, {}))
            systems.append(
                (
                    f"{det_name}_{fmt_code}_Rel70",
                    det_name,
                    fmt_code,
                    "Rel70",
                    preds_rel70,
                    {
                        "crops_275": len(probs_275),
                        "relabeled_275": int(st_rel_275.get("relabeled", 0)),
                        "relabeled_to_10_275": int(st_rel_275.get("relabeled_to_10", 0)),
                        "rejected_bg_275": 0,
                        "relabeled_005": int(st_rel_all.get("relabeled", 0)),
                        "rejected_bg_005": 0,
                    },
                )
            )
            systems.append(
                (
                    f"{det_name}_{fmt_code}_RR70_90",
                    det_name,
                    fmt_code,
                    "RR70_90",
                    preds_rr70_90,
                    {
                        "crops_275": len(probs_275),
                        "relabeled_275": int(st_rr_275.get("relabeled", 0)),
                        "relabeled_to_10_275": int(st_rr_275.get("relabeled_to_10", 0)),
                        "rejected_bg_275": int(st_rr_275.get("rejected_bg", 0)),
                        "relabeled_005": int(st_rr_all.get("relabeled", 0)),
                        "rejected_bg_005": int(st_rr_all.get("rejected_bg", 0)),
                    },
                )
            )

    pd.DataFrame(timing_rows).to_csv(OUT_DIR / "test_cpu_latency_500_and_1013.csv", index=False)

    # Verify once that COCOeval category-subset slicing matches running COCOeval with restricted catIds
    _, ce_verify = run_coco_eval(coco, systems[0][4])
    dt_v = coco.loadRes(systems[0][4])
    from pycocotools.cocoeval import COCOeval
    import contextlib, io

    with contextlib.redirect_stdout(io.StringIO()):
        ce_80 = COCOeval(coco, dt_v, iouType="bbox")
        ce_80.params.catIds = sorted(SIGNS_80_IDS)
        ce_80.evaluate()
        ce_80.accumulate()
        ce_80.summarize()
    sliced_80 = coco_scope_metrics(ce_verify, SIGNS_80_IDS)
    assert abs(sliced_80["mAP50_95"] - float(ce_80.stats[0])) < 1e-12
    assert abs(sliced_80["mAP50"] - float(ce_80.stats[1])) < 1e-12
    assert abs(sliced_80["AP_S"] - float(ce_80.stats[3])) < 1e-12

    print(f"\n[EVAL TEST] Scoring all {len(systems)} configurations across 82 / 80 / 79 classes...", flush=True)
    metric_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    hits_store: dict[tuple[float, str, str], dict[int, bool]] = {}
    fp_store: dict[tuple[float, str, str], dict[str, int]] = {}
    metrics_lookup: dict[tuple[str, float, str], dict[str, Any]] = {}

    for sys_name, det_name, fmt_code, pol_name, preds, v_stats in systems:
        _, ce_all = run_coco_eval(coco, preds)
        street_stats, _ = run_coco_eval(coco, preds, img_ids=sorted(street_ids))
        cropped_stats, _ = run_coco_eval(coco, preds, img_ids=sorted(cropped_ids))
        per_cls_df = extract_per_class_metrics(ce_all, names, gt_counts)
        if pol_name in ("Solo", "RR70_90"):
            per_cls_df.to_csv(PER_CLS_DIR / f"{sys_name}_per_class.csv", index=False)

        lt_map50 = float(per_cls_df[per_cls_df["is_long_tail"]]["AP50"].mean(skipna=True))
        fs_map50 = float(per_cls_df[per_cls_df["is_flip_sensitive"]]["AP50"].mean(skipna=True))
        lt_map50_95 = float(per_cls_df[per_cls_df["is_long_tail"]]["AP50_95"].mean(skipna=True))
        fs_map50_95 = float(per_cls_df[per_cls_df["is_flip_sensitive"]]["AP50_95"].mean(skipna=True))

        coco_by_scope = {sc_name: coco_scope_metrics(ce_all, sc_ids) for sc_name, sc_ids in SCOPES}

        for cut in THRESHOLDS:
            fixed_by_scope, diag, gt_hits, img_fps = evaluate_fixed_threshold_all_scopes(coco, preds, names, cut)
            for sc_name, _ in SCOPES:
                hits_store[(cut, sc_name, sys_name)] = gt_hits[sc_name]
                fp_store[(cut, sc_name, sys_name)] = img_fps[sc_name]
                row = {
                    "system": sys_name,
                    "detector": det_name,
                    "format": fmt_code,
                    "policy": pol_name,
                    **fixed_by_scope[sc_name],
                    **coco_by_scope[sc_name],
                    "long_tail_16_mAP50": lt_map50 if sc_name == "all_82" else float("nan"),
                    "long_tail_16_mAP50_95": lt_map50_95 if sc_name == "all_82" else float("nan"),
                    "flip_sens_20_mAP50": fs_map50 if sc_name == "all_82" else float("nan"),
                    "flip_sens_20_mAP50_95": fs_map50_95 if sc_name == "all_82" else float("nan"),
                    "street_mAP50": street_stats["mAP50"] if sc_name == "all_82" else float("nan"),
                    "cropped_mAP50": cropped_stats["mAP50"] if sc_name == "all_82" else float("nan"),
                }
                metric_rows.append(row)
                metrics_lookup[(sys_name, cut, sc_name)] = row

            diag_rows.append(
                {
                    "system": sys_name,
                    "detector": det_name,
                    "format": fmt_code,
                    "policy": pol_name,
                    "confidence": cut,
                    **diag,
                    **(v_stats if cut == 0.275 else {}),
                }
            )

        r80 = metrics_lookup[(sys_name, 0.275, "signs_80")]
        r82 = metrics_lookup[(sys_name, 0.275, "all_82")]
        r79 = metrics_lookup[(sys_name, 0.275, "signs_79")]
        print(
            f"  {sys_name:32s} | 80cls@0.275: <8={r80['tp_lt8']}/{r80['gt_lt8']}, "
            f"8-16={r80['tp_8_16']}/{r80['gt_8_16']} ({100*r80['recall_8_16']:.2f}%), "
            f"16-32={r80['tp_16_32']}/{r80['gt_16_32']}, >=32={r80['tp_ge32']}/{r80['gt_ge32']} | "
            f"P={100*r80['precision']:.2f}% R={100*r80['recall']:.2f}% F1={100*r80['f1']:.2f}% FP={r80['fp']} | "
            f"mAP50-95 (82/80/79)={100*r82['mAP50_95']:.2f}/{100*r80['mAP50_95']:.2f}/{100*r79['mAP50_95']:.2f}% | "
            f"AP_S(80)={100*r80['AP_S']:.2f}%",
            flush=True,
        )

    metrics_df = pd.DataFrame(metric_rows)
    diag_df = pd.DataFrame(diag_rows).fillna(0)
    metrics_df.to_csv(OUT_DIR / "test_metrics_full.csv", index=False)
    diag_df.to_csv(OUT_DIR / "test_diagnostics.csv", index=False)

    # Convenience wide side-by-side table at V2 locked threshold 0.275 (and V1 0.25)
    print("\n[BOOTSTRAP] Running 10,000-draw 291-cluster bootstrap (seed=42)...", flush=True)
    sys_names = [s[0] for s in systems]
    single_ci_df, paired_ci_df = run_cluster_bootstrap(
        gt_df, clusters, sys_names, hits_store, fp_store, metrics_lookup, n_boot=10000, seed=42
    )
    single_ci_df.to_csv(OUT_DIR / "test_bootstrap_single_ci95.csv", index=False)
    paired_ci_df.to_csv(OUT_DIR / "test_bootstrap_paired_ci95.csv", index=False)

    # Write cryptographic audit manifest for all files in reports/v2/phase4_test
    eval_meta = {
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "single_shot_test_evaluation": True,
        "test_images": 1013,
        "test_gt_boxes": 2178,
        "test_clusters": int(clusters.nunique()),
        "bootstrap_draws": 10000,
        "bootstrap_seed": 42,
        "systems_evaluated": len(systems),
    }
    (OUT_DIR / "phase4_test_eval_meta.json").write_text(
        json.dumps(eval_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    sums_lines = []
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            sums_lines.append(f"{sha256_bytes(p.read_bytes())}  {p.relative_to(OUT_DIR).as_posix()}\n")
    (OUT_DIR / "SHA256SUMS").write_text("".join(sums_lines), encoding="utf-8")
    print(f"\n[COMPLETE] All Phase 4 test tables & SHA256SUMS written to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
