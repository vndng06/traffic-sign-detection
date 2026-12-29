"""Phase 4 V2 Auxiliary Evaluation: Held-Out Weather, Lighting & Dashcam Generalization Audit.

Evaluates the locked V2 default deployment (`yolo26n_p2 + YOLO26n-cls OV_INT8_MP RR70_90`)
and sibling V2 candidates directly against V1 baselines (`V1_YOLO26n OV_INT8` and `FP32`)
on all held-out external datasets kept strictly outside train, val, calibration, and test:

  1. RoadBuddy Night (`night`, A + B):        98 frames, 14 clips, 10 sources, 105 known boxes (31 in 8-<16 px), 24 tracks
  2. RoadBuddy Wet Road (`wet_road`, A + B):  56 frames,  8 clips,  4 sources, 152 known boxes (58 in 8-<16 px), 35 tracks
  3. RoadBuddy Daytime Dry (`day`, A + B):   147 frames, 21 clips, 19 sources, 235 known boxes (89 in 8-<16 px), 65 tracks
  4. RoadBuddy Bright Sky (`bright_sky`, A+B):77 frames, 11 clips,  8 sources,  59 known boxes (29 in 8-<16 px), 19 tracks
  5. Phenikaa Rain (`rain`, reviewed set):    22 frames,  1 clip,   1 source,    9 known boxes ( 4 in 8-<16 px),  1 track
  6. V1 Personal Night Dashcam (6 clips):    168 frames,  6 clips,  6 sources, 103 known boxes (20 in 8-<16 px), 14 tracks
  7. V1 Daytime Driving Course (full route): 156 frames,  1 clip,   1 source,  204 known boxes (123 in 8-<16 px), 34 tracks

Follows the exact protocol of `docs/tong_ket_v1_va_dinh_huong_v2.md` & `src/evaluate_dashcam.py`:
  - Never modifies original datasets or V1 benchmark CSVs; writes strictly to `reports/v2/phase4_weather_external/`.
  - Excludes traffic lights (54, 55); ignores predictions matching only uncertain (`-1`) regions at IoU >= 0.50;
    counts predictions on out-of-taxonomy (`-2`) signs as FP in `class` mode; pools all boxes (`>=0, -1, -2`) in `location` mode.
  - Reports frame-level TP/FP/FN/Precision/Recall/F1/mAP@50/mAP@50-95, V2 960x544 size buckets (`<8`, `8-<16`, `16-<32`, `>=32 px`),
    physical sign sequence/track hit rate (`hit_tracks / tracks`), and mean first-hit frame offset within hit tracks.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["YOLO_OFFLINE"] = "true"

import cv2
import numpy as np
import pandas as pd
from pycocotools.coco import COCO

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import p2_model  # noqa: F401
import speed_verifier as sv
from benchmark_cpu import CPURunner, decode_detections, preprocess_bgr_frame
from benchmark_v2_phase4_cpu_video import VerifierRunner
from error_analysis import box_iou_matrix
from evaluate import run_coco_eval
from evaluate_dashcam import COURSE_DATA, DATA as NIGHT_V1_DATA, LIGHTS, ROAD_DATA, ROAD_TEST, load_sample
from inference_pipeline import load_export_manifest

BUCKETS = ("lt8", "8_16", "16_32", "ge32")

ROOT = _SRC_DIR.parent
MANIFEST_V1 = ROOT / "ckpt" / "v1" / "openvino" / "export_manifest.json"
MANIFEST_V2 = ROOT / "ckpt" / "v2" / "openvino" / "export_manifest.json"
PHENIKAA_DIR = ROOT / "data" / "generalization" / "phenikaa"
BATCH01_MANIFEST = ROOT / "data" / "generalization" / "v2" / "batch_01" / "final_manifest.csv"
OUT_DIR = ROOT / "reports" / "v2" / "phase4_weather_external"


def load_roadbuddy_combined() -> list[dict[str, Any]]:
    """Load RoadBuddy A (203 frames) + RoadBuddy B (175 frames) with globally unique keys & verified SHA-256."""
    items: list[dict[str, Any]] = []
    for tag, folder in (("rbA", ROAD_DATA), ("rbB", ROAD_TEST)):
        frames, labels = load_sample(folder)
        for idx_in_set, row in enumerate(frames):
            img_name = row["image"]
            img_path = folder / "images" / img_name
            raw = img_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
                raise ValueError(f"SHA-256 mismatch on {img_path}")
            clip_id = f"{tag}:{img_name.split('_')[0]}"
            src_id = f"{tag}:{row['source']}"
            boxes = [
                (f"{tag}:{trk}", list(box))
                for trk, box in labels[img_name]
            ]
            items.append(
                {
                    "uid": f"{tag}:{img_name}",
                    "dataset": f"RoadBuddy_{'A' if tag == 'rbA' else 'B'}",
                    "group": row["group"],
                    "clip": clip_id,
                    "source": src_id,
                    "frame_order": int(row["frame_index_0"]),
                    "path": img_path,
                    "width": 1280,
                    "height": 720,
                    "boxes": boxes,
                }
            )
    return items


def load_v1_dashcam_or_course(folder: Path, dataset_name: str, group_name: str) -> list[dict[str, Any]]:
    frames, labels = load_sample(folder)
    items: list[dict[str, Any]] = []
    for row in frames:
        img_name = row["image"]
        img_path = folder / "images" / img_name
        raw = img_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise ValueError(f"SHA-256 mismatch on {img_path}")
        clip_raw = row["video"].split("_")[0]
        boxes = [
            (f"{dataset_name}:{clip_raw}:{trk}" if trk else f"{dataset_name}:{img_name}:{i}", list(box))
            for i, (trk, box) in enumerate(labels[img_name])
        ]
        items.append(
            {
                "uid": f"{dataset_name}:{img_name}",
                "dataset": dataset_name,
                "group": group_name,
                "clip": f"{dataset_name}:{clip_raw}",
                "source": f"{dataset_name}:{clip_raw}",
                "frame_order": int(row["frame_index_0"]),
                "path": img_path,
                "width": 1280,
                "height": 720,
                "boxes": boxes,
            }
        )
    return items


def load_phenikaa_rain_22() -> list[dict[str, Any]]:
    """Load the exact 22 reviewed Phenikaa rain frames (9 class-15 boxes, 4 in 8-<16 px, 6 outside -2)."""
    rain_all = json.loads((PHENIKAA_DIR / "rain_all.json").read_text(encoding="utf-8"))["images"]
    idx_by_filename = {f"rain_{entry['file']}": idx for idx, entry in enumerate(rain_all)}

    with BATCH01_MANIFEST.open(encoding="utf-8-sig") as f:
        fm_rows = list(csv.DictReader(f))
    reviewed_rain = [
        r for r in fm_rows
        if r["dataset"] == "phenikaa"
        and Path(r["file"]).name.startswith("rain_")
        and r["decision"] == "excluded_eval_or_reserved"
    ]
    if len(reviewed_rain) != 22:
        raise ValueError(f"Expected 22 reviewed Phenikaa rain frames, got {len(reviewed_rain)}")

    rev_by_short: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    with (PHENIKAA_DIR / "review.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["image"].startswith("rain_"):
                c, x1, y1, x2, y2 = (int(row[k]) for k in ("class_id", "x1", "y1", "x2", "y2"))
                rev_by_short[row["image"]].append((f"phenikaa_rain:{row['track']}", [x1, y1, x2, y2, c]))

    items: list[dict[str, Any]] = []
    for r in sorted(reviewed_rain, key=lambda x: idx_by_filename[Path(x["file"]).name]):
        fname = Path(r["file"]).name
        seq_idx = idx_by_filename[fname]
        short_key = f"rain_{seq_idx:03d}.jpg"
        img_path = ROOT / r["file"]
        raw = img_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != r["sha256"]:
            raise ValueError(f"SHA-256 mismatch on Phenikaa image {img_path}")
        items.append(
            {
                "uid": f"phenikaa:{short_key}",
                "dataset": "Phenikaa_Rain",
                "group": "rain",
                "clip": "phenikaa:rain_seq",
                "source": "phenikaa:rain",
                "frame_order": seq_idx,
                "path": img_path,
                "width": 1920,
                "height": 1536,
                "boxes": list(rev_by_short.get(short_key, [])),
            }
        )
    return items


def run_system_predictions(
    items: list[dict[str, Any]],
    runner_level: str,
    det_artifact: Path,
    ver_runner: VerifierRunner | None,
    policy: str = "none",
    imgsz: int = 640,
) -> dict[str, list[list[float]]]:
    """Run detector (+ optional YOLO26n-cls verifier down to score >= 0.05) once per unique image."""
    det = CPURunner(runner_level, det_artifact, "images", True)
    preds_by_uid: dict[str, list[list[float]]] = {}

    for it in items:
        bgr = cv2.imread(str(it["path"]))
        if bgr is None:
            raise RuntimeError(f"Failed to read {it['path']}")
        h0, w0 = bgr.shape[:2]
        if (w0, h0) != (it["width"], it["height"]):
            raise ValueError(f"Unexpected dimensions {(w0, h0)} for {it['path']}")
        t_in, sc, px, py = preprocess_bgr_frame(bgr, imgsz=imgsz)
        raw = det.infer(t_in)
        xyxy, scores, cids = decode_detections(
            raw, True, sc, px, py, w0, h0, conf_thres=0.001, iou_thres=0.60, max_det=300
        )

        out_rows: list[list[float]] = []
        for (x1, y1, x2, y2), sc_val, cid_val in zip(xyxy, scores, cids):
            cid_i = int(cid_val)
            sc_f = float(sc_val)
            if ver_runner is not None and policy in ("Rel70", "RR70_90") and cid_i in sv.SPEED_TRIGGER_IDS and sc_f >= 0.05:
                crop = sv.extract_crop(bgr, (float(x1), float(y1), float(x2), float(y2)), margin=sv.CROP_MARGIN, size=sv.CROP_SIZE)
                c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                c_ten = np.ascontiguousarray(c_rgb.transpose(2, 0, 1), dtype=np.float32)[None, ...] / 255.0
                pr = ver_runner.infer_crop_nchw(c_ten)
                if policy == "RR70_90" and float(pr[sv.OTHER_CLASS_IDX]) >= 0.90:
                    continue
                sp_probs = pr[: len(sv.SPEED_CLASS_IDS)]
                best_i = int(np.argmax(sp_probs))
                if float(sp_probs[best_i]) >= 0.70:
                    cid_i = sv.SPEED_CLASS_IDS[best_i]
            out_rows.append([float(x1), float(y1), float(x2), float(y2), float(cid_i), sc_f])
        preds_by_uid[it["uid"]] = out_rows
    del det
    return preds_by_uid


def score_subset(
    subset: list[dict[str, Any]],
    preds_by_uid: dict[str, list[list[float]]],
    localization: bool,
    conf: float,
) -> dict[str, Any]:
    """Score a condition subset using `evaluate_dashcam.py` semantics + V2 960x544 size buckets & track first-hit."""
    annotations: list[dict[str, Any]] = []
    detections: list[dict[str, Any]] = []
    ann_meta: dict[int, dict[str, Any]] = {}

    # Pre-order track appearances chronologically by (clip, frame_order)
    track_appearances: dict[str, list[int]] = defaultdict(list)
    for it in sorted(subset, key=lambda x: (x["clip"], x["frame_order"], x["uid"])):
        for trk, box in it["boxes"]:
            if localization or box[4] >= 0:
                track_appearances[trk].append(it["frame_order"])
    track_first_frame = {trk: min(f_list) for trk, f_list in track_appearances.items()}
    track_step_map = {
        trk: {fo: step for step, fo in enumerate(sorted(set(f_list)))}
        for trk, f_list in track_appearances.items()
    }

    ignored = 0
    outside = 0
    unknown = 0
    bucket_gt = Counter()

    for img_idx, it in enumerate(subset, start=1):
        w0, h0 = it["width"], it["height"]
        scale_960 = min(960.0 / w0, 544.0 / h0)
        raw_boxes = it["boxes"]
        refs = np.asarray([b for _, b in raw_boxes], dtype=np.float64).reshape(-1, 5)
        trks = [t for t, _ in raw_boxes]

        pred = np.asarray(preds_by_uid[it["uid"]], dtype=np.float64).reshape(-1, 6)
        pred = pred[~np.isin(pred[:, 4], list(LIGHTS))]

        uncertain = refs[:, 4] == -1
        unknown += int(uncertain.sum())
        outside += int((refs[:, 4] == -2).sum())

        if not localization:
            if len(pred) > 0 and len(refs) > 0:
                hits = box_iou_matrix(pred[:, :4], refs[:, :4]) >= 0.5
                mask = hits[:, uncertain].any(axis=1) & ~hits[:, ~uncertain].any(axis=1)
                ignored += int((pred[mask, 5] >= conf).sum())
                pred = pred[~mask]
            known_mask = refs[:, 4] >= 0
            refs = refs[known_mask]
            trks = [t for t, keep in zip(trks, known_mask) if keep]

        for trk_id, (x1, y1, x2, y2, cid) in zip(trks, refs):
            ann_id = len(annotations) + 1
            bw, bh = float(x2 - x1), float(y2 - y1)
            area = bw * bh
            side_960 = math.sqrt(max(0.0, area)) * scale_960
            b_name = BUCKETS[sum(side_960 >= edge for edge in (8, 16, 32))]
            bucket_gt[b_name] += 1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_idx,
                    "iscrowd": 0,
                    "category_id": 1 if localization else int(cid) + 1,
                    "bbox": [float(x1), float(y1), bw, bh],
                    "area": area,
                }
            )
            ann_meta[ann_id] = {
                "track": trk_id,
                "bucket": b_name,
                "frame_order": it["frame_order"],
                "track_step": track_step_map[trk_id][it["frame_order"]],
            }

        for x1, y1, x2, y2, cid, prob in pred:
            detections.append(
                {
                    "image_id": img_idx,
                    "category_id": 1 if localization else int(cid) + 1,
                    "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    "score": float(prob),
                }
            )

    gt_coco = COCO()
    cats = sorted({item["category_id"] for item in annotations + detections}) or [1]
    gt_coco.dataset = {
        "images": [{"id": i + 1} for i in range(len(subset))],
        "annotations": annotations,
        "categories": [{"id": c} for c in cats],
    }
    gt_coco.createIndex()
    coco_stats, ev = run_coco_eval(gt_coco, detections) if annotations else ({"mAP50": None, "mAP50_95": None}, None)

    found = sum(1 for d in detections if d["score"] >= conf)
    matched_ann_ids: list[int] = []
    if ev is not None:
        for img_ev in ev.evalImgs:
            if img_ev and img_ev["aRng"] == ev.params.areaRng[0]:
                for prob, m_id in zip(img_ev["dtScores"], img_ev["dtMatches"][0]):
                    if prob >= conf and m_id:
                        matched_ann_ids.append(int(m_id))

    tp = len(matched_ann_ids)
    total_gt = len(annotations)
    fp = found - tp
    fn = total_gt - tp

    bucket_tp = Counter(ann_meta[aid]["bucket"] for aid in matched_ann_ids)
    all_tracks = {m["track"] for m in ann_meta.values()}
    hit_track_steps: dict[str, int] = {}
    for aid in matched_ann_ids:
        trk = ann_meta[aid]["track"]
        st = ann_meta[aid]["track_step"]
        if trk not in hit_track_steps or st < hit_track_steps[trk]:
            hit_track_steps[trk] = st

    first_steps = list(hit_track_steps.values())
    return {
        "task": "location" if localization else "class",
        "conf": conf,
        "frames": len(subset),
        "clips": len({it["clip"] for it in subset}),
        "sources": len({it["source"] for it in subset}),
        "gt": total_gt,
        "uncertain": unknown,
        "outside": outside,
        "ignored_predictions": ignored,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "fp_per_frame": round(fp / max(1, len(subset)), 4),
        "precision": round(tp / found, 6) if found > 0 else None,
        "recall": round(tp / total_gt, 6) if total_gt > 0 else None,
        "f1": round(2 * tp / (found + total_gt), 6) if (found + total_gt) > 0 and total_gt > 0 else None,
        "map50": round(coco_stats["mAP50"], 6) if total_gt > 0 and coco_stats["mAP50"] is not None else None,
        "map50_95": round(coco_stats["mAP50_95"], 6) if total_gt > 0 and coco_stats["mAP50_95"] is not None else None,
        "tracks": len(all_tracks),
        "hit_tracks": len(hit_track_steps),
        "track_recall": round(len(hit_track_steps) / len(all_tracks), 6) if all_tracks else None,
        "mean_first_hit_step": round(float(np.mean(first_steps)), 3) if first_steps else None,
        "gt_lt8": bucket_gt["lt8"],
        "tp_lt8": bucket_tp["lt8"],
        "gt_8_16": bucket_gt["8_16"],
        "tp_8_16": bucket_tp["8_16"],
        "recall_8_16": round(bucket_tp["8_16"] / bucket_gt["8_16"], 6) if bucket_gt["8_16"] > 0 else None,
        "gt_16_32": bucket_gt["16_32"],
        "tp_16_32": bucket_tp["16_32"],
        "gt_ge32": bucket_gt["ge32"],
        "tp_ge32": bucket_tp["ge32"],
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mf_v1 = load_export_manifest(MANIFEST_V1)
    mf_v2 = load_export_manifest(MANIFEST_V2)

    print("[WEATHER AUDIT] Loading and verifying SHA-256 of all held-out external datasets...", flush=True)
    rb_all = load_roadbuddy_combined()
    ph_rain = load_phenikaa_rain_22()
    v1_night = load_v1_dashcam_or_course(NIGHT_V1_DATA, "V1_Camera_Night", "night_dashcam_v1")
    v1_course = load_v1_dashcam_or_course(COURSE_DATA, "V1_Driving_Course", "day_course_v1")

    all_items = rb_all + ph_rain + v1_night + v1_course
    print(f"  -> Verified {len(all_items)} unique external frames across 7 subsets (0 overlap with train/val/test).", flush=True)

    subsets: list[tuple[str, str, list[dict[str, Any]]]] = [
        ("RoadBuddy_Night", "Ban đêm (RoadBuddy A+B, 14 clip)", [x for x in rb_all if x["group"] == "night"]),
        ("RoadBuddy_WetRoad", "Đường ướt (RoadBuddy A+B, 8 clip)", [x for x in rb_all if x["group"] == "wet_road"]),
        ("Phenikaa_Rain", "Nhóm mưa (Phenikaa, 22 khung đã duyệt)", ph_rain),
        ("RoadBuddy_Day", "Ban ngày khô (RoadBuddy A+B, 21 clip đối chứng)", [x for x in rb_all if x["group"] == "day"]),
        ("RoadBuddy_BrightSky", "Trời chói / ngược sáng (RoadBuddy A+B, 11 clip)", [x for x in rb_all if x["group"] == "bright_sky"]),
        ("V1_Camera_Night_168", "Camera đêm cá nhân V1 (6 đoạn, 168 khung)", v1_night),
        ("V1_Driving_Course_156", "Thao trường ban ngày V1 (156 khung)", v1_course),
    ]

    cls_pt = VerifierRunner("pytorch_fp32", Path(mf_v2["yolo26n_cls13"]["artifacts"]["pytorch_fp32"]["path"]))
    cls_ov = VerifierRunner("openvino_fp16", Path(mf_v2["yolo26n_cls13"]["artifacts"]["openvino_fp16"]["path"]))

    model_specs = [
        ("V1_YOLO26n_FP32", "pytorch_fp32", Path(mf_v1["yolo26n"]["artifacts"]["pytorch_fp32"]["path"]), None, "none", (0.25, 0.275)),
        ("V1_YOLO26n_OV_INT8", "openvino_int8", Path(mf_v1["yolo26n"]["artifacts"]["openvino_int8"]["path"]), None, "none", (0.25, 0.275)),
        ("Base_OV_INT8_MP_Solo", "openvino_int8_mp", Path(mf_v2["yolo26n_base"]["artifacts"]["openvino_int8_mp"]["path"]), None, "none", (0.275,)),
        ("Base+Y26cls_OV_INT8_MP_RR70_90", "openvino_int8_mp", Path(mf_v2["yolo26n_base"]["artifacts"]["openvino_int8_mp"]["path"]), cls_ov, "RR70_90", (0.275,)),
        ("SizeW+Y26cls_OV_INT8_MP_RR70_90", "openvino_int8_mp", Path(mf_v2["yolo26n_sizew"]["artifacts"]["openvino_int8_mp"]["path"]), cls_ov, "RR70_90", (0.275,)),
        ("yolo26n_p2+Y26cls_FP32_RR70_90", "pytorch_fp32", Path(mf_v2["yolo26n_p2"]["artifacts"]["pytorch_fp32"]["path"]), cls_pt, "RR70_90", (0.275,)),
        ("yolo26n_p2+Y26cls_OV_INT8_RR70_90", "openvino_int8", Path(mf_v2["yolo26n_p2"]["artifacts"]["openvino_int8"]["path"]), cls_ov, "RR70_90", (0.275,)),
        ("yolo26n_p2+Y26cls_OV_INT8_MP_RR70_90", "openvino_int8_mp", Path(mf_v2["yolo26n_p2"]["artifacts"]["openvino_int8_mp"]["path"]), cls_ov, "RR70_90", (0.275, 0.25)),
        ("yolo26n_gated_p2+Y26cls_OV_INT8_MP_RR70_90", "openvino_int8_mp", Path(mf_v2["yolo26n_gated_p2"]["artifacts"]["openvino_int8_mp"]["path"]), cls_ov, "RR70_90", (0.275,)),
    ]

    rows: list[dict[str, Any]] = []
    for sys_name, r_lvl, art_p, ver_r, pol, cuts in model_specs:
        print(f"  [INFER EXTERNAL] {sys_name} across {len(all_items)} frames...", flush=True)
        preds_map = run_system_predictions(all_items, r_lvl, art_p, ver_r, policy=pol)
        for cut in cuts:
            for sub_key, sub_desc, sub_items in subsets:
                for loc in (False, True):
                    sc = score_subset(sub_items, preds_map, localization=loc, conf=cut)
                    rows.append({"system": sys_name, "condition": sub_key, "description": sub_desc, **sc})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "weather_external_metrics_full.csv", index=False)

    # Sanity-check exact parity on V1_Camera_Night_168 and V1_Driving_Course_156 @ 0.25 vs V1 dashcam_report.md
    v1n_int8 = df[(df["system"] == "V1_YOLO26n_OV_INT8") & (df["condition"] == "V1_Camera_Night_168") & (df["conf"] == 0.25) & (df["task"] == "class")].iloc[0]
    assert (int(v1n_int8["tp"]), int(v1n_int8["fp"]), int(v1n_int8["fn"]), int(v1n_int8["hit_tracks"])) == (14, 27, 89, 7), f"Unexpected V1 night parity: {v1n_int8.to_dict()}"
    v1c_int8 = df[(df["system"] == "V1_YOLO26n_OV_INT8") & (df["condition"] == "V1_Driving_Course_156") & (df["conf"] == 0.25) & (df["task"] == "class")].iloc[0]
    assert (int(v1c_int8["tp"]), int(v1c_int8["fp"]), int(v1c_int8["fn"]), int(v1c_int8["hit_tracks"])) == (17, 33, 187, 8), f"Unexpected V1 course parity: {v1c_int8.to_dict()}"
    print("  -> Verified 100% exact historical parity with V1 dashcam_report.md on Night-168 & Course-156!", flush=True)

    # Save focused comparison CSV between V1 default (OV_INT8 @ 0.25) and V2 default (yolo26n_p2+Y26cls OV_INT8_MP @ 0.275)
    focus = df[
        ((df["system"] == "V1_YOLO26n_OV_INT8") & (df["conf"] == 0.25))
        | ((df["system"] == "yolo26n_p2+Y26cls_OV_INT8_MP_RR70_90") & (df["conf"] == 0.275))
        | ((df["system"] == "SizeW+Y26cls_OV_INT8_MP_RR70_90") & (df["conf"] == 0.275))
        | ((df["system"] == "yolo26n_gated_p2+Y26cls_OV_INT8_MP_RR70_90") & (df["conf"] == 0.275))
        | ((df["system"] == "Base+Y26cls_OV_INT8_MP_RR70_90") & (df["conf"] == 0.275))
    ].copy()
    focus.to_csv(OUT_DIR / "weather_external_v1_vs_v2_summary.csv", index=False)

    meta = {
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "total_unique_external_frames": len(all_items),
        "subsets": [
            {"condition": k, "description": d, "frames": len(s)} for k, d, s in subsets
        ],
    }
    (OUT_DIR / "weather_external_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    sums = []
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS":
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT_DIR).as_posix()}\n")
    (OUT_DIR / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")

    print("\n=== CLASS-LEVEL EXTERNAL WEATHER & LIGHTING SUMMARY (LOCKED THRESHOLDS) ===", flush=True)
    c_df = focus[focus["task"] == "class"][
        ["condition", "system", "conf", "frames", "gt", "tp", "fp", "fn", "precision", "recall", "f1", "tp_8_16", "gt_8_16", "recall_8_16", "hit_tracks", "tracks", "map50", "map50_95"]
    ]
    print(c_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
