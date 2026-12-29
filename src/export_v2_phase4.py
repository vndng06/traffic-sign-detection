"""Phase 4 V2 Step 1 & Step 2: Official verification, OpenVINO INT8 / INT8_MP / FP16 export,
output parity audit, and manifest generation under ckpt/exported_v2/.

Strictly read-only with respect to data/raw/, data/processed/, ckpt/main/, ckpt/ablation/,
and V1's ckpt/exported/. Does not touch test images or labels.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["YOLO_OFFLINE"] = "true"

import cv2
import nncf
import numpy as np
import onnxruntime as ort
import openvino as ov
import psutil
import torch
from ultralytics import YOLO

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import p2_model  # noqa: F401 - required to unpickle P2 / GatedP2 checkpoints
import speed_verifier as sv
from benchmark_cpu import CPURunner, decode_detections, preprocess_bgr_frame
from export_quantize import (
    export_openvino_fp16,
    file_size_mb,
    letterbox_rgb_nchw,
    load_calib_images,
    quantize_openvino_int8,
)
from inference_pipeline import load_export_manifest

ROOT = _SRC_DIR.parent
EXPORT_V2_DIR = ROOT / "ckpt" / "v2" / "openvino"
MANIFEST_V2_PATH = EXPORT_V2_DIR / "export_manifest.json"
PHASE4_REPORT_DIR = ROOT / "reports" / "v2" / "phase4_test"
CALIB_FILE = ROOT / "data" / "processed" / "calib_images.txt"
V1_MANIFEST_PATH = ROOT / "ckpt" / "v1" / "openvino" / "export_manifest.json"

LOCKED_CHECKPOINTS = [
    (
        "yolo26n_base",
        "detector",
        ROOT / "ckpt/v2/pytorch/yolo26n_base.pt",
        "5f15708b10632b29d391fde80d1d9aaa575ef687857a0703315c64e4c31a5222",
    ),
    (
        "yolo26n_sizew",
        "detector",
        ROOT / "ckpt/v2/pytorch/yolo26n_sizew.pt",
        "441e9624ef9089dd6468fcf6f3f61fe31e0ea5a4f3295e2ab0396655baf9249a",
    ),
    (
        "yolo26n_p2",
        "detector",
        ROOT / "ckpt/v2/pytorch/yolo26n_p2.pt",
        "5360e4268637991b85a25e03e3d6b1e69f5540eab8782ec3d3e863dbca3261ff",
    ),
    (
        "yolo26n_gated_p2",
        "detector",
        ROOT / "ckpt/v2/pytorch/yolo26n_gated_p2.pt",
        "bf3fdb71615508c1a71a6745463886e1dd59447a5d9a47a33a1a923b84f7399c",
    ),
    (
        "yolo26n_cls13",
        "verifier",
        ROOT / "ckpt/v2/pytorch/yolo26n_cls13.pt",
        "d59ae286863deee178ab0084131bc76fc99229f21a0e1b34216126f8fb310b37",
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def artifact_hashes_and_bytes(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".xml":
        bin_p = path.with_suffix(".bin")
        xml_b = path.stat().st_size
        bin_b = bin_p.stat().st_size
        xml_sha = sha256_file(path)
        bin_sha = sha256_file(bin_p)
        comb = hashlib.sha256(f"{xml_sha}:{bin_sha}".encode("ascii")).hexdigest()
        return {
            "bytes": xml_b + bin_b,
            "size_mb": file_size_mb(path),
            "sha256": comb,
            "xml_sha256": xml_sha,
            "bin_sha256": bin_sha,
            "xml_bytes": xml_b,
            "bin_bytes": bin_b,
        }
    b = path.stat().st_size
    return {
        "bytes": b,
        "size_mb": file_size_mb(path),
        "sha256": sha256_file(path),
    }


def verify_step1_inputs() -> tuple[list[Path], dict[str, Any]]:
    ckpt_records = []
    for name, role, pt_path, expected_sha in LOCKED_CHECKPOINTS:
        if not pt_path.is_file():
            raise FileNotFoundError(f"Missing locked checkpoint {name}: {pt_path}")
        actual_sha = sha256_file(pt_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {name} ({pt_path}): expected {expected_sha}, got {actual_sha}"
            )
        ckpt_records.append(
            {
                "name": name,
                "role": role,
                "path": pt_path.relative_to(ROOT).as_posix(),
                "bytes": pt_path.stat().st_size,
                "size_mb": file_size_mb(pt_path),
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "verified": True,
            }
        )

    calib_paths = load_calib_images(CALIB_FILE, max_count=None)
    if len(calib_paths) != 400:
        raise ValueError(f"Expected exactly 400 calibration images, got {len(calib_paths)}")

    calib_file_sha = sha256_file(CALIB_FILE)
    agg = hashlib.sha256()
    for cp in calib_paths:
        agg.update(cp.name.encode("utf-8"))
        agg.update(b"\0")
        agg.update(sha256_file(cp).encode("ascii"))
        agg.update(b"\n")
    calib_content_sha = agg.hexdigest()

    # Confirm zero leakage against val (V1 & vn_final) and test (1,013 stems, filename-only check)
    cal_stems = {p.stem for p in calib_paths}
    val_v1_stems = {p.stem for p in (ROOT / "data/processed/val/images").iterdir()}
    val_v2_stems = {p.stem for p in (ROOT / "data/generalization/v2/vn_final/val/images").iterdir()}
    test_stems = {p.stem for p in (ROOT / "data/processed/test/images").iterdir()}
    if (cal_stems & val_v1_stems) or (cal_stems & val_v2_stems) or (cal_stems & test_stems):
        raise ValueError("Leakage detected between calib_images.txt and val/test splits!")

    bat = psutil.sensors_battery()
    report = {
        "verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "openvino": ov.__version__,
            "nncf": nncf.__version__,
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
            "power_plugged": bool(bat.power_plugged) if bat else None,
            "battery_percent": float(bat.percent) if bat else None,
        },
        "v1_export_manifest_sha256": sha256_file(V1_MANIFEST_PATH),
        "calibration": {
            "file": CALIB_FILE.relative_to(ROOT).as_posix(),
            "file_sha256": calib_file_sha,
            "images_aggregate_sha256": calib_content_sha,
            "count": len(calib_paths),
            "unique_count": len(set(calib_paths)),
            "overlap_val_v1": len(cal_stems & val_v1_stems),
            "overlap_val_vn_final": len(cal_stems & val_v2_stems),
            "overlap_test": len(cal_stems & test_stems),
        },
        "checkpoints": ckpt_records,
    }
    return calib_paths, report


def export_detector_onnx_fp32(pt_path: Path, out_onnx: Path, imgsz: int = 640, opset: int = 17) -> dict[str, Any]:
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    net = YOLO(str(pt_path)).model.float().eval().cpu()
    net.end2end = True
    net.fuse(verbose=False)
    net.model[-1].export = True
    net.model[-1].format = "onnx"
    net.model[-1].max_det = 300
    x = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        ref = net(x).numpy()
    torch.onnx.export(
        net,
        x,
        str(out_onnx),
        opset_version=opset,
        dynamo=False,
        input_names=["images"],
        output_names=["output0"],
    )
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    out_shape = [int(d) if isinstance(d, int) else -1 for d in out.shape]
    if out_shape != list(ref.shape):
        raise RuntimeError(f"ONNX output shape {out_shape} != PyTorch shape {list(ref.shape)}")
    return {
        "path": str(out_onnx.resolve()),
        "format_code": "ONNX_FP32",
        "input_name": inp.name,
        "input_shape": [int(d) if isinstance(d, int) else -1 for d in inp.shape],
        "output_name": out.name,
        "output_shape": out_shape,
        "nms_free": True,
        **artifact_hashes_and_bytes(out_onnx),
    }


def quantize_ov_int8_head_fp32(
    onnx_fp32: Path,
    out_xml: Path,
    calib_paths: list[Path],
    imgsz: int = 640,
) -> dict[str, Any]:
    """NNCF MIXED INT8 keeping the final Detect head (model.23 on P3-P5; model.26 on P2/GatedP2) in FP32."""
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ov_model = ov.convert_model(str(onnx_fp32))

    head_ops = []
    for op in ov_model.get_ordered_ops():
        low = op.get_friendly_name().lower()
        if any(
            tok in low
            for tok in ("model.23", "model/23", "model.26", "model/26", "detect", "one2one", "one2many")
        ):
            head_ops.append(op.get_friendly_name())
    if not head_ops:
        raise RuntimeError(f"No Detect head ops matched in {onnx_fp32}")

    def _transform_fn(img_p: Path) -> dict[str, np.ndarray]:
        tensor, _, _, _ = letterbox_rgb_nchw(img_p, imgsz=imgsz)
        return {"images": tensor}

    calib_dataset = nncf.Dataset(calib_paths, _transform_fn)
    quantized = nncf.quantize(
        model=ov_model,
        calibration_dataset=calib_dataset,
        preset=nncf.QuantizationPreset.MIXED,
        subset_size=len(calib_paths),
        fast_bias_correction=True,
        ignored_scope=nncf.IgnoredScope(names=head_ops),
    )
    ov.save_model(quantized, str(out_xml), compress_to_fp16=False)
    return {
        "path": str(out_xml.resolve()),
        "format_code": "OV_INT8_MP",
        "calib_images": len(calib_paths),
        "mixed_precision": True,
        "head_precision": "FP32",
        "ignored_head_ops": len(head_ops),
        **artifact_hashes_and_bytes(out_xml),
    }


class _ClsExportWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs, _ = self.model(x)
        return probs


def export_verifier_v2(pt_path: Path, out_dir: Path, opset: int = 17) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[Path]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "yolo26n_cls13_fp32.onnx"
    xml_path = out_dir / "openvino_fp16" / "yolo26n_cls13_fp16.xml"

    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    m = sv.build_classifier(arch="yolo26n-cls", pretrained_path=None, dropout=0.0, num_classes=13).eval()
    m.load_state_dict(ck["state_dict"])
    wrapper = _ClsExportWrapper(m).eval()

    x = torch.zeros(1, 3, sv.CROP_SIZE, sv.CROP_SIZE, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        x,
        str(onnx_path),
        opset_version=opset,
        dynamo=False,
        input_names=["images"],
        output_names=["probs"],
    )
    export_openvino_fp16(onnx_path, xml_path)

    onnx_info = {
        "path": str(onnx_path.resolve()),
        "format_code": "ONNX_FP32",
        "input_name": "images",
        "input_shape": [1, 3, sv.CROP_SIZE, sv.CROP_SIZE],
        "output_name": "probs",
        "output_shape": [1, 13],
        "nms_free": False,
        **artifact_hashes_and_bytes(onnx_path),
    }
    ov_fp16_info = {
        "path": str(xml_path.resolve()),
        "format_code": "OV_FP16",
        "input_shape": [1, 3, sv.CROP_SIZE, sv.CROP_SIZE],
        "output_shape": [1, 13],
        **artifact_hashes_and_bytes(xml_path),
    }
    pt_info = {
        "path": str(pt_path.resolve()),
        "format_code": "PYTORCH_FP32",
        **artifact_hashes_and_bytes(pt_path),
    }
    return pt_info, onnx_info, ov_fp16_info, wrapper


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ub = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(1e-9, ua + ub - inter)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float64).ravel()
    fb = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    return float(np.dot(fa, fb) / denom) if denom > 0 else 0.0


def check_detector_parity(
    pt_path: Path,
    onnx_path: Path,
    ov_int8_xml: Path,
    ov_mp_xml: Path,
    sample_imgs: list[Path],
    imgsz: int = 640,
    conf_thres: float = 0.275,
) -> dict[str, Any]:
    runners = {
        "pytorch_fp32": CPURunner("pytorch_fp32", pt_path, "images", True),
        "onnx_fp32": CPURunner("onnx_fp32", onnx_path, "images", True),
        "openvino_int8": CPURunner("openvino_int8", ov_int8_xml, "images", True),
        "openvino_int8_mp": CPURunner("openvino_int8_mp", ov_mp_xml, "images", True),
    }

    per_fmt: dict[str, dict[str, Any]] = {}
    raw_by_fmt: dict[str, list[np.ndarray]] = {k: [] for k in runners}
    dets_by_fmt: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {k: [] for k in runners}

    for img_p in sample_imgs:
        bgr = cv2.imread(str(img_p))
        h0, w0 = bgr.shape[:2]
        tensor, sc, px, py = preprocess_bgr_frame(bgr, imgsz=imgsz)
        for k, r in runners.items():
            out = r.infer(tensor)
            if list(out.shape) != [1, 300, 6] or not bool(np.isfinite(out).all()):
                raise RuntimeError(f"Invalid detector output for {k} on {img_p.name}: shape={out.shape}")
            raw_by_fmt[k].append(out)
            dets_by_fmt[k].append(decode_detections(out, True, sc, px, py, w0, h0, conf_thres=conf_thres))

    for k in ("onnx_fp32", "openvino_int8", "openvino_int8_mp"):
        cos_list = [_cosine_sim(a, b) for a, b in zip(raw_by_fmt["pytorch_fp32"], raw_by_fmt[k])]
        max_diffs = [float(np.max(np.abs(a - b))) for a, b in zip(raw_by_fmt["pytorch_fp32"], raw_by_fmt[k])]
        pt_total = 0
        fmt_total = 0
        matched_same_cls = 0
        ious = []
        score_diffs = []
        for (b_pt, s_pt, c_pt), (b_fm, s_fm, c_fm) in zip(dets_by_fmt["pytorch_fp32"], dets_by_fmt[k]):
            pt_total += len(b_pt)
            fmt_total += len(b_fm)
            used = set()
            for i in range(len(b_pt)):
                best_j = -1
                best_iou = 0.0
                for j in range(len(b_fm)):
                    if j in used or int(c_pt[i]) != int(c_fm[j]):
                        continue
                    v = _box_iou_xyxy(b_pt[i], b_fm[j])
                    if v >= 0.5 and v > best_iou:
                        best_iou = v
                        best_j = j
                if best_j >= 0:
                    used.add(best_j)
                    matched_same_cls += 1
                    ious.append(best_iou)
                    score_diffs.append(abs(float(s_pt[i]) - float(s_fm[best_j])))
        per_fmt[k] = {
            "sample_images": len(sample_imgs),
            "shape_ok": True,
            "finite": True,
            "shape": [1, 300, 6],
            "mean_cosine_vs_pytorch_fp32": round(float(np.mean(cos_list)), 6),
            "max_abs_diff_vs_pytorch_fp32": round(float(max(max_diffs)), 5),
            "pt_dets_ge_0275": pt_total,
            "fmt_dets_ge_0275": fmt_total,
            "matched_same_cls_ge_0275": matched_same_cls,
            "match_rate_vs_pt": round(matched_same_cls / max(1, pt_total), 4),
            "mean_matched_iou": round(float(np.mean(ious)), 5) if ious else 1.0,
            "mean_matched_score_abs_diff": round(float(np.mean(score_diffs)), 5) if score_diffs else 0.0,
        }
    return per_fmt


def check_verifier_parity(
    pt_wrapper: torch.nn.Module,
    onnx_path: Path,
    ov_fp16_xml: Path,
    calib_paths: list[Path],
) -> dict[str, Any]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    core = ov.Core()
    compiled = core.compile_model(str(ov_fp16_xml), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
    req = compiled.create_infer_request()

    crops = []
    for p in calib_paths[:16]:
        bgr = cv2.imread(str(p))
        h, w = bgr.shape[:2]
        # Take centered crop of size ~25% of image to simulate traffic sign patches
        cx, cy = w * 0.5, h * 0.5
        s = min(w, h) * 0.25
        crop = sv.extract_crop(bgr, (cx - s, cy - s, cx + s, cy + s), margin=sv.CROP_MARGIN, size=sv.CROP_SIZE)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        ten = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)[None, ...] / 255.0
        crops.append(ten)

    out_pt, out_onnx, out_ov = [], [], []
    for ten in crops:
        with torch.no_grad():
            p_pt = pt_wrapper(torch.from_numpy(ten)).numpy()
        p_ox = sess.run(None, {"images": ten})[0]
        p_ov = req.infer({0: ten})[compiled.output(0)].copy()
        for label, arr in (("onnx_fp32", p_ox), ("openvino_fp16", p_ov)):
            if list(arr.shape) != [1, 13] or not bool(np.isfinite(arr).all()):
                raise RuntimeError(f"Invalid verifier output for {label}: shape={arr.shape}")
        out_pt.append(p_pt[0])
        out_onnx.append(p_ox[0])
        out_ov.append(p_ov[0])

    pt_arr = np.stack(out_pt)
    ox_arr = np.stack(out_onnx)
    ov_arr = np.stack(out_ov)
    return {
        "onnx_fp32": {
            "sample_crops": len(crops),
            "shape_ok": True,
            "finite": True,
            "shape": [1, 13],
            "cosine_vs_pytorch_fp32": round(_cosine_sim(pt_arr, ox_arr), 6),
            "max_abs_diff_vs_pytorch_fp32": round(float(np.max(np.abs(pt_arr - ox_arr))), 6),
            "top1_agreement_vs_pytorch_fp32": round(
                float(np.mean(np.argmax(pt_arr, axis=1) == np.argmax(ox_arr, axis=1))), 4
            ),
        },
        "openvino_fp16": {
            "sample_crops": len(crops),
            "shape_ok": True,
            "finite": True,
            "shape": [1, 13],
            "prob_sum_mean": round(float(np.mean(ov_arr.sum(axis=1))), 6),
            "cosine_vs_pytorch_fp32": round(_cosine_sim(pt_arr, ov_arr), 6),
            "max_abs_diff_vs_pytorch_fp32": round(float(np.max(np.abs(pt_arr - ov_arr))), 6),
            "top1_agreement_vs_pytorch_fp32": round(
                float(np.mean(np.argmax(pt_arr, axis=1) == np.argmax(ov_arr, axis=1))), 4
            ),
        },
    }


def _rel_to_manifest(path_str: str) -> str:
    p = Path(path_str).resolve()
    return Path(os.path.relpath(p, MANIFEST_V2_PATH.resolve().parent)).as_posix()


def main() -> None:
    EXPORT_V2_DIR.mkdir(parents=True, exist_ok=True)
    PHASE4_REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("[STEP 1] Verifying 5 locked Phase 3 checkpoints & 400 calibration images...", flush=True)
    calib_paths, step1_report = verify_step1_inputs()
    (PHASE4_REPORT_DIR / "step1_verification.json").write_text(
        json.dumps(step1_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"  -> Verified 5/5 checkpoints & {len(calib_paths)} calibration images "
        f"(power_plugged={step1_report['environment']['power_plugged']})",
        flush=True,
    )

    sample_imgs = calib_paths[:5]
    manifest: dict[str, Any] = {}

    # Export 4 detectors
    for name, role, pt_path, expected_sha in LOCKED_CHECKPOINTS:
        if role != "detector":
            continue
        t0 = time.perf_counter()
        print(f"\n[STEP 2] Exporting detector {name} ({pt_path.relative_to(ROOT)})...", flush=True)
        det_dir = EXPORT_V2_DIR / name
        onnx_fp32 = det_dir / f"{name}_fp32.onnx"
        ov_int8_xml = det_dir / "openvino_int8" / f"{name}_int8.xml"
        ov_mp_xml = det_dir / "openvino_int8_mp" / f"{name}_int8_mp.xml"

        pt_info = {
            "path": str(pt_path.resolve()),
            "format_code": "PYTORCH_FP32",
            **artifact_hashes_and_bytes(pt_path),
        }
        onnx_info = export_detector_onnx_fp32(pt_path, onnx_fp32, imgsz=640, opset=17)
        print(f"  -> ONNX FP32: {onnx_info['size_mb']:.2f} MiB (sha256={onnx_info['sha256'][:12]}...)", flush=True)

        quantize_openvino_int8(
            onnx_fp32, ov_int8_xml, input_name="images", calib_paths=calib_paths, imgsz=640, mixed_precision=False
        )
        ov_int8_info = {
            "path": str(ov_int8_xml.resolve()),
            "format_code": "OV_INT8",
            "calib_images": len(calib_paths),
            "mixed_precision": False,
            "ignored_head_ops": 0,
            **artifact_hashes_and_bytes(ov_int8_xml),
        }
        print(f"  -> OV_INT8:   {ov_int8_info['size_mb']:.2f} MiB (sha256={ov_int8_info['sha256'][:12]}...)", flush=True)

        ov_mp_info = quantize_ov_int8_head_fp32(onnx_fp32, ov_mp_xml, calib_paths=calib_paths, imgsz=640)
        print(
            f"  -> OV_INT8_MP:{ov_mp_info['size_mb']:.2f} MiB "
            f"(ignored_head_ops={ov_mp_info['ignored_head_ops']}, sha256={ov_mp_info['sha256'][:12]}...)",
            flush=True,
        )

        parity = check_detector_parity(pt_path, onnx_fp32, ov_int8_xml, ov_mp_xml, sample_imgs, imgsz=640)
        for fmt_k, p_info in parity.items():
            print(
                f"     [PARITY {fmt_k:16s}] cos={p_info['mean_cosine_vs_pytorch_fp32']:.5f} | "
                f"matched@0.275={p_info['matched_same_cls_ge_0275']}/{p_info['pt_dets_ge_0275']} | "
                f"mean_iou={p_info['mean_matched_iou']:.4f}",
                flush=True,
            )

        artifacts = {
            "pytorch_fp32": {**pt_info, "path": _rel_to_manifest(pt_info["path"])},
            "onnx_fp32": {**onnx_info, "path": _rel_to_manifest(onnx_info["path"])},
            "openvino_int8": {**ov_int8_info, "path": _rel_to_manifest(ov_int8_info["path"])},
            "openvino_int8_mp": {**ov_mp_info, "path": _rel_to_manifest(ov_mp_info["path"])},
        }
        manifest[name] = {
            "model": name,
            "role": "detector",
            "imgsz": 640,
            "opset": 17,
            "nms_free": True,
            "input_name": "images",
            "output_shape": [1, 300, 6],
            "source_sha256": expected_sha,
            "calib_file": step1_report["calibration"]["file"],
            "calib_file_sha256": step1_report["calibration"]["file_sha256"],
            "calib_images": len(calib_paths),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "artifacts": artifacts,
            "sanity_check": parity,
        }

    # Export 13-class YOLO26n-cls verifier
    v_name, _, v_pt, v_sha = LOCKED_CHECKPOINTS[-1]
    t0 = time.perf_counter()
    print(f"\n[STEP 2] Exporting speed verifier {v_name} ({v_pt.relative_to(ROOT)})...", flush=True)
    v_pt_info, v_onnx_info, v_fp16_info, wrapper = export_verifier_v2(v_pt, EXPORT_V2_DIR / v_name, opset=17)
    v_parity = check_verifier_parity(
        wrapper,
        Path(v_onnx_info["path"]),
        Path(v_fp16_info["path"]),
        calib_paths,
    )
    print(
        f"  -> OV_FP16:   {v_fp16_info['size_mb']:.2f} MiB (sha256={v_fp16_info['sha256'][:12]}...) | "
        f"cos={v_parity['openvino_fp16']['cosine_vs_pytorch_fp32']:.6f} | "
        f"max_diff={v_parity['openvino_fp16']['max_abs_diff_vs_pytorch_fp32']:.6f} | "
        f"top1_agree={v_parity['openvino_fp16']['top1_agreement_vs_pytorch_fp32']:.4f}",
        flush=True,
    )

    manifest[v_name] = {
        "model": v_name,
        "role": "speed_verifier_13cls",
        "imgsz": sv.CROP_SIZE,
        "opset": 17,
        "nms_free": False,
        "input_name": "images",
        "output_shape": [1, 13],
        "source_sha256": v_sha,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "artifacts": {
            "pytorch_fp32": {**v_pt_info, "path": _rel_to_manifest(v_pt_info["path"])},
            "onnx_fp32": {**v_onnx_info, "path": _rel_to_manifest(v_onnx_info["path"])},
            "openvino_fp16": {**v_fp16_info, "path": _rel_to_manifest(v_fp16_info["path"])},
        },
        "sanity_check": v_parity,
    }

    tmp_p = MANIFEST_V2_PATH.with_suffix(".json.tmp")
    tmp_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_p.replace(MANIFEST_V2_PATH)
    (PHASE4_REPORT_DIR / "export_manifest_v2.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Validate compatibility with inference_pipeline.load_export_manifest and confirm V1 untouched
    loaded = load_export_manifest(MANIFEST_V2_PATH)
    assert set(loaded.keys()) == {x[0] for x in LOCKED_CHECKPOINTS}
    assert sha256_file(V1_MANIFEST_PATH) == step1_report["v1_export_manifest_sha256"], "V1 manifest modified!"
    print(f"\n[DONE] Saved & validated {MANIFEST_V2_PATH} (V1 ckpt/exported untouched).", flush=True)


if __name__ == "__main__":
    main()
