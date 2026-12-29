"""Phase 4 V2 Step 3: Pure-CPU Synchronous & Video/Dashcam Stream Benchmark on Full AC Power.

Measures all 4 locked V2 systems (yolo26n_base, yolo26n_sizew, yolo26n_p2, yolo26n_gated_p2)
solo and paired with the 13-class YOLO26n-cls verifier (RR70_90 @ conf=0.275), alongside
V1_YOLO26n as a same-session hardware control:
  1. Synchronous CPU benchmark on 985 vn_final/val images (FP32, OV_INT8, OV_INT8_MP):
     - T_pre, T_infer, T_post, detector mean/P50/P95/FPS, verifier amortized & per-crop cost,
       and combined system mean/P50/P95/FPS.
     - Includes 50-frame yolo26n_base OV_INT8 canary probes before & after every detector
       (especially yolo26n_gated_p2) and asserts AC power (`power_plugged == True`) throughout.
  2. Real video & dashcam streaming benchmark (Sync Q=1 LATENCY and Async x4 Q=1 THROUGHPUT):
     - Measures OV_INT8 and OV_INT8_MP (Solo and +YOLO26n-cls OV_FP16 RR70_90) plus V1_YOLO26n
       across synthetic street demo + 4 external dashcam videos (daytime intersection, urban street,
       night road, and Hanoi multi-lane avenue).

Does NOT open or touch `data/processed/test/`. Saves tables to `reports/v2/phase4_test/`.
"""
from __future__ import annotations

import gc
import json
import os
import platform
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["YOLO_OFFLINE"] = "true"

import cv2
import numpy as np
import openvino as ov
import pandas as pd
import psutil
import torch

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import p2_model  # noqa: F401
import speed_verifier as sv
from benchmark_cpu import CPURunner, decode_detections, preprocess_bgr_frame
from verify_v2_dataset import VN_FINAL
from evaluate import resolve_split_dirs
from export_quantize import file_size_mb
from inference_pipeline import load_export_manifest

ROOT = _SRC_DIR.parent
MANIFEST_V2 = ROOT / "ckpt" / "v2" / "openvino" / "export_manifest.json"
MANIFEST_V1 = ROOT / "ckpt" / "v1" / "openvino" / "export_manifest.json"
OUT_DIR = ROOT / "reports" / "v2" / "phase4_test"

DETECTORS_V2 = ("yolo26n_base", "yolo26n_sizew", "yolo26n_p2", "yolo26n_gated_p2")
VIDEOS = [
    ("vietnam_street_demo.mp4", ROOT / "reports/demo/vietnam_street_demo.mp4", 0),
    ("nguyen_thi_minh_khai.mp4", ROOT / "data/dashcam/nguyen_thi_minh_khai.mp4", 0),
    ("pho_ban_ngay.mp4", ROOT / "data/dashcam/pho_ban_ngay.mp4", 0),
    ("duong_dem.mp4", ROOT / "data/dashcam/duong_dem.mp4", 0),
    ("ha_noi_1.mp4", ROOT / "data/dashcam/ha_noi_1.mp4", 500),
]


def check_power_state() -> dict[str, Any]:
    bat = psutil.sensors_battery()
    if bat is None:
        return {"power_plugged": True, "percent": 100.0}
    return {"power_plugged": bool(bat.power_plugged), "percent": float(bat.percent)}


class VerifierRunner:
    """Uniform wrapper for 13-class YOLO26n-cls verifier in PyTorch FP32 or OpenVINO FP16."""

    def __init__(self, mode: str, artifact_path: Path) -> None:
        self.mode = mode
        self.path = artifact_path
        self.size_mb = file_size_mb(artifact_path)
        if mode == "pytorch_fp32":
            ck = torch.load(artifact_path, map_location="cpu", weights_only=False)
            m = sv.build_classifier(arch="yolo26n-cls", pretrained_path=None, dropout=0.0, num_classes=13).eval()
            m.load_state_dict(ck["state_dict"])
            self._pt = m.float().cpu()
            self._ov_compiled = None
            self._ov_req = None
        elif mode == "openvino_fp16":
            core = ov.Core()
            self._ov_compiled = core.compile_model(str(artifact_path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
            self._ov_req = self._ov_compiled.create_infer_request()
            self._pt = None
        else:
            raise ValueError(f"Unsupported verifier mode: {mode}")

    def warmup(self, n: int = 20) -> None:
        dummy = np.zeros((1, 3, sv.CROP_SIZE, sv.CROP_SIZE), dtype=np.float32)
        for _ in range(n):
            self.infer_crop_nchw(dummy)

    def infer_crop_nchw(self, tensor_nchw: np.ndarray) -> np.ndarray:
        if self._pt is not None:
            with torch.inference_mode():
                pr, _ = self._pt(torch.from_numpy(tensor_nchw))
            return pr[0].detach().cpu().numpy()
        return self._ov_req.infer({0: tensor_nchw})[self._ov_compiled.output(0)][0].copy()

    def verify_frame_detections(
        self,
        frame_bgr: np.ndarray,
        boxes: np.ndarray,
        scores: np.ndarray,
        class_ids: np.ndarray,
        tau_cls: float = 0.70,
        tau_bg: float = 0.90,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
        """Apply RR70_90 selective verification on detections already filtered to operating conf."""
        if len(boxes) == 0:
            return boxes, scores, class_ids, 0, 0, 0
        keep_mask = np.ones(len(boxes), dtype=bool)
        new_cids = class_ids.copy()
        n_crops = 0
        n_relab = 0
        n_rej = 0
        for i in range(len(boxes)):
            cid = int(new_cids[i])
            if cid not in sv.SPEED_TRIGGER_IDS:
                continue
            n_crops += 1
            crop = sv.extract_crop(frame_bgr, boxes[i], margin=sv.CROP_MARGIN, size=sv.CROP_SIZE)
            c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            c_ten = np.ascontiguousarray(c_rgb.transpose(2, 0, 1), dtype=np.float32)[None, ...] / 255.0
            pr = self.infer_crop_nchw(c_ten)
            if float(pr[sv.OTHER_CLASS_IDX]) >= tau_bg:
                keep_mask[i] = False
                n_rej += 1
                continue
            sp_probs = pr[: len(sv.SPEED_CLASS_IDS)]
            best_i = int(np.argmax(sp_probs))
            best_p = float(sp_probs[best_i])
            best_det = sv.SPEED_CLASS_IDS[best_i]
            if best_det != cid and best_p >= tau_cls:
                new_cids[i] = best_det
                n_relab += 1
        if not np.all(keep_mask):
            return boxes[keep_mask], scores[keep_mask], new_cids[keep_mask], n_crops, n_relab, n_rej
        return boxes, scores, new_cids, n_crops, n_relab, n_rej


def measure_canary_50(canary_xml: Path, canary_frames: list[np.ndarray]) -> float:
    """Run a 50-frame yolo26n_base OV_INT8 probe to detect any CPU clock throttling."""
    runner = CPURunner("openvino_int8", canary_xml, "images", True)
    for f in canary_frames[:10]:
        t_in, sc, px, py = preprocess_bgr_frame(f, imgsz=640)
        raw = runner.infer(t_in)
        _ = decode_detections(raw, True, sc, px, py, f.shape[1], f.shape[0], 0.275)
    times = []
    for f in canary_frames:
        t0 = time.perf_counter()
        t_in, sc, px, py = preprocess_bgr_frame(f, imgsz=640)
        raw = runner.infer(t_in)
        _ = decode_detections(raw, True, sc, px, py, f.shape[1], f.shape[0], 0.275)
        times.append((time.perf_counter() - t0) * 1000.0)
    del runner
    return float(np.mean(times))


def benchmark_sync_config(
    det_name: str,
    fmt_code: str,
    runner_level: str,
    det_artifact: Path,
    ver_runner: VerifierRunner | None,
    frames_bgr: list[np.ndarray],
    conf_thres: float,
    canary_ref_ms: float,
    canary_xml: Path,
) -> list[dict[str, Any]]:
    gc.collect()
    pwr_start = check_power_state()
    if not pwr_start["power_plugged"]:
        raise RuntimeError(f"AC power unplugged before {det_name} [{fmt_code}]!")

    proc = psutil.Process(os.getpid())
    det_runner = CPURunner(runner_level, det_artifact, "images", True)
    det_size_mb = file_size_mb(det_artifact)

    # Warmup 20 images
    for f in frames_bgr[:20]:
        t_in, sc, px, py = preprocess_bgr_frame(f, imgsz=640)
        raw = det_runner.infer(t_in)
        _ = decode_detections(raw, True, sc, px, py, f.shape[1], f.shape[0], conf_thres)
    if ver_runner is not None:
        ver_runner.warmup(20)

    n = len(frames_bgr)
    pre_ms = np.empty(n, dtype=np.float64)
    inf_ms = np.empty(n, dtype=np.float64)
    post_ms = np.empty(n, dtype=np.float64)
    ver_ms = np.zeros(n, dtype=np.float64)
    peak_rss = proc.memory_info().rss

    n_imgs_trig = 0
    n_crops = 0
    n_relab = 0
    n_rej = 0
    n_dets_solo = 0
    n_dets_ver = 0

    for i, frame in enumerate(frames_bgr):
        h0, w0 = frame.shape[:2]
        t0 = time.perf_counter()
        t_in, sc, px, py = preprocess_bgr_frame(frame, imgsz=640)
        t1 = time.perf_counter()
        raw = det_runner.infer(t_in)
        t2 = time.perf_counter()
        boxes, scores, cids = decode_detections(raw, True, sc, px, py, w0, h0, conf_thres=conf_thres)
        t3 = time.perf_counter()

        pre_ms[i] = (t1 - t0) * 1000.0
        inf_ms[i] = (t2 - t1) * 1000.0
        post_ms[i] = (t3 - t2) * 1000.0
        n_dets_solo += len(boxes)

        if ver_runner is not None:
            tv0 = time.perf_counter()
            v_boxes, _, _, c_cnt, r_cnt, j_cnt = ver_runner.verify_frame_detections(
                frame, boxes, scores, cids, tau_cls=0.70, tau_bg=0.90
            )
            tv1 = time.perf_counter()
            ver_ms[i] = (tv1 - tv0) * 1000.0
            n_dets_ver += len(v_boxes)
            if c_cnt > 0:
                n_imgs_trig += 1
                n_crops += c_cnt
                n_relab += r_cnt
                n_rej += j_cnt
        if (i & 31) == 0:
            peak_rss = max(peak_rss, proc.memory_info().rss)

    del det_runner
    pwr_end = check_power_state()
    canary_after_ms = measure_canary_50(canary_xml, frames_bgr[:50])
    canary_ratio = canary_after_ms / canary_ref_ms

    det_e2e = pre_ms + inf_ms + post_ms
    tot_e2e = det_e2e + ver_ms
    rss_mib = round(peak_rss / (1024**2), 1)
    ts = datetime.now().astimezone().isoformat(timespec="seconds")

    solo_row = {
        "measured_at": ts,
        "detector": det_name,
        "format": fmt_code,
        "mode": "Solo",
        "conf_thres": conf_thres,
        "frames": n,
        "size_mb": round(det_size_mb, 2),
        "T_pre_ms": round(float(pre_ms.mean()), 3),
        "T_infer_ms": round(float(inf_ms.mean()), 3),
        "T_post_ms": round(float(post_ms.mean()), 3),
        "ver_amortized_ms": 0.0,
        "ver_p95_ms": 0.0,
        "ver_per_crop_ms": 0.0,
        "mean_ms": round(float(det_e2e.mean()), 3),
        "p50_ms": round(float(np.percentile(det_e2e, 50)), 3),
        "p95_ms": round(float(np.percentile(det_e2e, 95)), 3),
        "fps": round(float(1000.0 / det_e2e.mean()), 2),
        "imgs_triggered": 0,
        "crops_triggered": 0,
        "relabeled": 0,
        "rejected_bg": 0,
        "total_detections": n_dets_solo,
        "rss_peak_mib": rss_mib,
        "power_plugged": pwr_start["power_plugged"] and pwr_end["power_plugged"],
        "canary_after_ms": round(canary_after_ms, 3),
        "canary_ratio": round(canary_ratio, 3),
    }
    rows = [solo_row]
    if ver_runner is not None:
        ver_tag = "+Y26cls_FP32_RR70_90" if ver_runner.mode == "pytorch_fp32" else "+Y26cls_FP16_RR70_90"
        rows.append(
            {
                "measured_at": ts,
                "detector": det_name,
                "format": fmt_code,
                "mode": ver_tag,
                "conf_thres": conf_thres,
                "frames": n,
                "size_mb": round(det_size_mb + ver_runner.size_mb, 2),
                "T_pre_ms": round(float(pre_ms.mean()), 3),
                "T_infer_ms": round(float(inf_ms.mean()), 3),
                "T_post_ms": round(float(post_ms.mean()), 3),
                "ver_amortized_ms": round(float(ver_ms.mean()), 3),
                "ver_p95_ms": round(float(np.percentile(ver_ms, 95)), 3),
                "ver_per_crop_ms": round(float(ver_ms.sum() / max(1, n_crops)), 3),
                "mean_ms": round(float(tot_e2e.mean()), 3),
                "p50_ms": round(float(np.percentile(tot_e2e, 50)), 3),
                "p95_ms": round(float(np.percentile(tot_e2e, 95)), 3),
                "fps": round(float(1000.0 / tot_e2e.mean()), 2),
                "imgs_triggered": n_imgs_trig,
                "crops_triggered": n_crops,
                "relabeled": n_relab,
                "rejected_bg": n_rej,
                "total_detections": n_dets_ver,
                "rss_peak_mib": rss_mib,
                "power_plugged": pwr_start["power_plugged"] and pwr_end["power_plugged"],
                "canary_after_ms": round(canary_after_ms, 3),
                "canary_ratio": round(canary_ratio, 3),
            }
        )
    return rows


class V2VideoStreamPipeline:
    """Producer-Consumer OpenVINO CPU video pipeline supporting optional stage-2 YOLO26n-cls RR70_90."""

    def __init__(
        self,
        det_xml: Path,
        cls_xml: Path | None,
        *,
        async_ov: bool,
        num_requests: int = 4,
        queue_size: int = 1,
        conf_thres: float = 0.275,
        imgsz: int = 640,
    ) -> None:
        core = ov.Core()
        self.async_ov = async_ov
        self.queue_size = queue_size
        self.conf_thres = conf_thres
        self.imgsz = imgsz
        if async_ov:
            self._det_compiled = core.compile_model(str(det_xml), "CPU", {"PERFORMANCE_HINT": "THROUGHPUT"})
            self.nreq = num_requests
            self._det_req = None
        else:
            self._det_compiled = core.compile_model(str(det_xml), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
            self.nreq = 1
            self._det_req = self._det_compiled.create_infer_request()

        self._ver = VerifierRunner("openvino_fp16", cls_xml) if cls_xml is not None else None
        if self._ver is not None:
            self._ver.warmup(10)

    def run_video(self, video_path: Path, max_frames: int = 0) -> dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        stop = threading.Event()
        in_q: queue.Queue[Any] = queue.Queue(self.queue_size)
        out_q: queue.Queue[Any] = queue.Queue(self.queue_size)
        slots = threading.Semaphore(self.queue_size + self.nreq)
        sentinel = object()
        errors: list[BaseException] = []
        starts: deque[float] = deque()

        def put(q: queue.Queue[Any], val: Any) -> None:
            while not stop.is_set():
                try:
                    q.put(val, timeout=0.05)
                    return
                except queue.Full:
                    continue

        def items(q: queue.Queue[Any]) -> Iterator[Any]:
            while not stop.is_set():
                try:
                    it = q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if it is sentinel:
                    break
                yield it

        def producer() -> None:
            try:
                idx = 0
                while not stop.is_set():
                    if max_frames > 0 and idx >= max_frames:
                        break
                    while not slots.acquire(timeout=0.05):
                        if stop.is_set():
                            return
                    t_read = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        slots.release()
                        break
                    starts.append(t_read)
                    t0 = time.perf_counter()
                    tensor, sc, px, py = preprocess_bgr_frame(frame, imgsz=self.imgsz)
                    pre_ms = (time.perf_counter() - t0) * 1000.0
                    put(in_q, (tensor, (idx, frame, sc, px, py, pre_ms)))
                    idx += 1
            except BaseException as exc:
                errors.append(exc)
                stop.set()
            finally:
                put(in_q, sentinel)

        def finish(raw: np.ndarray, data: tuple[Any, ...], submitted: float, received: float) -> None:
            idx, frame, sc, px, py, pre_ms = data
            h, w = frame.shape[:2]
            boxes, scores, cids = decode_detections(raw, True, sc, px, py, w, h, conf_thres=self.conf_thres)
            inf_ms = (received - submitted) * 1000.0
            post_ms = (time.perf_counter() - received) * 1000.0
            put(out_q, (idx, frame, boxes, scores, cids, pre_ms, inf_ms, post_ms))

        def on_done(req: Any, userdata: Any) -> None:
            try:
                rec = time.perf_counter()
                data, sub = userdata
                finish(req.get_output_tensor(0).data.copy(), data, sub, rec)
            except BaseException as exc:
                errors.append(exc)
                stop.set()

        def consumer() -> None:
            try:
                if self.async_ov:
                    aq = ov.AsyncInferQueue(self._det_compiled, self.nreq)
                    aq.set_callback(on_done)
                    try:
                        for tensor, data in items(in_q):
                            aq.start_async({0: tensor}, (data, time.perf_counter()))
                    finally:
                        aq.wait_all()
                else:
                    out_port = self._det_compiled.output(0)
                    for tensor, data in items(in_q):
                        sub = time.perf_counter()
                        raw = self._det_req.infer({0: tensor})[out_port].copy()
                        finish(raw, data, sub, time.perf_counter())
            except BaseException as exc:
                errors.append(exc)
                stop.set()
            finally:
                put(out_q, sentinel)

        proc = psutil.Process(os.getpid())
        peak_rss = proc.memory_info().rss
        latencies: list[float] = []
        ver_ms_list: list[float] = []
        total_dets = 0
        trig_frames = 0
        total_crops = 0
        total_relab = 0
        total_rej = 0

        t_prod = threading.Thread(target=producer, daemon=True)
        t_cons = threading.Thread(target=consumer, daemon=True)
        t_wall0 = time.perf_counter()
        t_prod.start()
        t_cons.start()

        pending: dict[int, tuple[Any, ...]] = {}
        next_idx = 0
        try:
            for item in items(out_q):
                pending[item[0]] = item
                while next_idx in pending and not stop.is_set():
                    _, frame, boxes, scores, cids, _, _, _ = pending.pop(next_idx)
                    if self._ver is not None:
                        tv0 = time.perf_counter()
                        boxes, scores, cids, c_cnt, r_cnt, j_cnt = self._ver.verify_frame_detections(
                            frame, boxes, scores, cids, tau_cls=0.70, tau_bg=0.90
                        )
                        ver_ms_list.append((time.perf_counter() - tv0) * 1000.0)
                        if c_cnt > 0:
                            trig_frames += 1
                            total_crops += c_cnt
                            total_relab += r_cnt
                            total_rej += j_cnt
                    else:
                        ver_ms_list.append(0.0)
                    total_dets += len(boxes)
                    latencies.append((time.perf_counter() - starts.popleft()) * 1000.0)
                    slots.release()
                    next_idx += 1
                    if (next_idx & 15) == 0:
                        peak_rss = max(peak_rss, proc.memory_info().rss)
            if errors:
                raise errors[0]
        finally:
            stop.set()
            t_prod.join(timeout=5)
            t_cons.join(timeout=5)
            cap.release()

        wall_sec = time.perf_counter() - t_wall0
        lat_arr = np.array(latencies, dtype=np.float64)
        ver_arr = np.array(ver_ms_list, dtype=np.float64)
        return {
            "frames": next_idx,
            "wall_sec": round(wall_sec, 4),
            "throughput_fps": round(next_idx / wall_sec, 2),
            "latency_mean_ms": round(float(lat_arr.mean()), 2),
            "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "ver_amortized_ms": round(float(ver_arr.mean()), 3),
            "trig_frames": trig_frames,
            "crops": total_crops,
            "relabeled": total_relab,
            "rejected_bg": total_rej,
            "detections": total_dets,
            "rss_peak_mib": round(max(peak_rss, proc.memory_info().rss) / (1024**2), 1),
        }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)

    mf_v2 = load_export_manifest(MANIFEST_V2)
    mf_v1 = load_export_manifest(MANIFEST_V1)

    # Preload 985 vn_final/val frames into memory for zero-disk-jitter CPU benchmarking
    val_img_dir, _, _ = resolve_split_dirs(VN_FINAL / "D.yaml", "val")
    val_paths = sorted(val_img_dir.iterdir())
    assert len(val_paths) == 985
    print(f"[STEP 3A] Preloading {len(val_paths)} vn_final/val images into RAM...", flush=True)
    val_frames = [cv2.imread(str(p)) for p in val_paths]
    if any(f is None for f in val_frames):
        raise RuntimeError("Failed to decode one or more val images")

    canary_xml = Path(mf_v2["yolo26n_base"]["artifacts"]["openvino_int8"]["path"])
    canary_ref_ms = measure_canary_50(canary_xml, val_frames[:50])
    print(
        f"  -> AC Power check: {check_power_state()} | Canary yolo26n_base OV_INT8 (50 imgs): {canary_ref_ms:.2f} ms",
        flush=True,
    )

    cls_pt_path = Path(mf_v2["yolo26n_cls13"]["artifacts"]["pytorch_fp32"]["path"])
    cls_ov_path = Path(mf_v2["yolo26n_cls13"]["artifacts"]["openvino_fp16"]["path"])
    ver_pt = VerifierRunner("pytorch_fp32", cls_pt_path)
    ver_ov = VerifierRunner("openvino_fp16", cls_ov_path)

    sync_rows: list[dict[str, Any]] = []

    # 1. V1 historical hardware controls in the exact same AC session
    v1_pt = Path(mf_v1["yolo26n"]["artifacts"]["pytorch_fp32"]["path"])
    v1_ov = Path(mf_v1["yolo26n"]["artifacts"]["openvino_int8"]["path"])
    for fmt_code, r_lvl, art_p in (
        ("FP32", "pytorch_fp32", v1_pt),
        ("OV_INT8", "openvino_int8", v1_ov),
    ):
        print(f"  [SYNC] Benchmarking V1_YOLO26n [{fmt_code}] @ conf=0.25...", flush=True)
        res = benchmark_sync_config(
            "V1_YOLO26n", fmt_code, r_lvl, art_p, None, val_frames, 0.25, canary_ref_ms, canary_xml
        )
        sync_rows.extend(res)
        r0 = res[0]
        print(
            f"    -> {r0['mean_ms']:.2f} ms (P50={r0['p50_ms']:.2f}, P95={r0['p95_ms']:.2f}, {r0['fps']:.2f} FPS) "
            f"| canary={r0['canary_after_ms']:.2f}ms ({r0['canary_ratio']:.2f}x)",
            flush=True,
        )

    # 2. All 4 locked V2 detectors x {FP32, OV_INT8, OV_INT8_MP} x {Solo, +YOLO26n-cls RR70_90}
    for det_name in DETECTORS_V2:
        arts = mf_v2[det_name]["artifacts"]
        for fmt_code, r_lvl, art_key, ver_r in (
            ("FP32", "pytorch_fp32", "pytorch_fp32", ver_pt),
            ("OV_INT8", "openvino_int8", "openvino_int8", ver_ov),
            ("OV_INT8_MP", "openvino_int8_mp", "openvino_int8_mp", ver_ov),
        ):
            print(f"  [SYNC] Benchmarking {det_name} [{fmt_code}] (Solo & +Y26cls RR70_90) @ conf=0.275...", flush=True)
            res = benchmark_sync_config(
                det_name,
                fmt_code,
                r_lvl,
                Path(arts[art_key]["path"]),
                ver_r,
                val_frames,
                0.275,
                canary_ref_ms,
                canary_xml,
            )
            sync_rows.extend(res)
            rs, rv = res[0], res[1]
            print(
                f"    -> Solo: {rs['mean_ms']:.2f}ms (P50={rs['p50_ms']:.2f}, P95={rs['p95_ms']:.2f}, {rs['fps']:.2f} FPS) | "
                f"+Y26cls: {rv['mean_ms']:.2f}ms (P50={rv['p50_ms']:.2f}, P95={rv['p95_ms']:.2f}, {rv['fps']:.2f} FPS, "
                f"+{rv['ver_amortized_ms']:.2f}ms/img, {rv['ver_per_crop_ms']:.2f}ms/crop, crops={rv['crops_triggered']}) | "
                f"canary={rv['canary_after_ms']:.2f}ms ({rv['canary_ratio']:.2f}x)",
                flush=True,
            )

    del val_frames
    gc.collect()

    sync_df = pd.DataFrame(sync_rows)
    sync_csv = OUT_DIR / "cpu_sync_benchmark_v2.csv"
    sync_df.to_csv(sync_csv, index=False)
    print(f"\n[SAVED] {sync_csv} ({len(sync_df)} rows)", flush=True)

    # Part 3B: Video & Dashcam Stream Benchmark
    print("\n[STEP 3B] Benchmarking Video & Dashcam Streams (Sync Q=1 & Async x4 Q=1)...", flush=True)
    video_configs: list[tuple[str, str, str, Path, Path | None, float]] = [
        ("V1_YOLO26n", "OV_INT8", "Solo", v1_ov, None, 0.25),
    ]
    for det_name in DETECTORS_V2:
        arts = mf_v2[det_name]["artifacts"]
        for fmt_code, art_key in (("OV_INT8", "openvino_int8"), ("OV_INT8_MP", "openvino_int8_mp")):
            det_xml = Path(arts[art_key]["path"])
            video_configs.append((det_name, fmt_code, "Solo", det_xml, None, 0.275))
            video_configs.append((det_name, fmt_code, "+Y26cls_FP16_RR70_90", det_xml, cls_ov_path, 0.275))

    video_rows: list[dict[str, Any]] = []
    for sys_det, fmt_code, ver_mode, det_xml, cls_xml_opt, conf_t in video_configs:
        for async_flag, sched_label in ((False, "Sync_Q1"), (True, "Async4_Q1")):
            pwr = check_power_state()
            if not pwr["power_plugged"]:
                raise RuntimeError("AC power unplugged during video benchmark!")
            pipe = V2VideoStreamPipeline(
                det_xml,
                cls_xml_opt,
                async_ov=async_flag,
                num_requests=4,
                queue_size=1,
                conf_thres=conf_t,
            )
            # Warmup 20 frames on first clip
            _ = pipe.run_video(VIDEOS[0][1], max_frames=20)
            for v_label, v_path, max_f in VIDEOS:
                stats = pipe.run_video(v_path, max_frames=max_f)
                row = {
                    "measured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "detector": sys_det,
                    "format": fmt_code,
                    "mode": ver_mode,
                    "schedule": sched_label,
                    "nreq": pipe.nreq,
                    "queue_size": 1,
                    "conf_thres": conf_t,
                    "video": v_label,
                    **stats,
                    "kpi_fps_gt30": stats["throughput_fps"] > 30.0,
                    "kpi_mean_lt33_3": stats["latency_mean_ms"] < (1000.0 / 30.0),
                    "power_plugged": check_power_state()["power_plugged"],
                }
                video_rows.append(row)
            del pipe
            gc.collect()
            sub = [r for r in video_rows if r["detector"] == sys_det and r["format"] == fmt_code and r["mode"] == ver_mode and r["schedule"] == sched_label]
            med_fps = float(np.median([r["throughput_fps"] for r in sub]))
            med_mean = float(np.median([r["latency_mean_ms"] for r in sub]))
            med_p95 = float(np.median([r["latency_p95_ms"] for r in sub]))
            print(
                f"  [VIDEO] {sys_det:14s} | {fmt_code:10s} | {ver_mode:20s} | {sched_label:9s} -> "
                f"median FPS={med_fps:6.2f}, median Mean={med_mean:6.2f}ms, median P95={med_p95:6.2f}ms",
                flush=True,
            )

    vid_df = pd.DataFrame(video_rows)
    vid_csv = OUT_DIR / "cpu_video_dashcam_benchmark_v2.csv"
    vid_df.to_csv(vid_csv, index=False)

    # Aggregate median across the 5 videos per configuration
    agg_df = (
        vid_df.groupby(["detector", "format", "mode", "schedule", "nreq", "queue_size", "conf_thres"], as_index=False)
        .agg(
            videos=("video", "count"),
            total_frames=("frames", "sum"),
            min_fps=("throughput_fps", "min"),
            median_fps=("throughput_fps", "median"),
            median_latency_mean_ms=("latency_mean_ms", "median"),
            median_latency_p50_ms=("latency_p50_ms", "median"),
            median_latency_p95_ms=("latency_p95_ms", "median"),
            max_latency_p95_ms=("latency_p95_ms", "max"),
            mean_ver_amortized_ms=("ver_amortized_ms", "mean"),
            total_crops=("crops", "sum"),
            total_relabeled=("relabeled", "sum"),
            total_rejected_bg=("rejected_bg", "sum"),
            max_rss_mib=("rss_peak_mib", "max"),
        )
    )
    agg_csv = OUT_DIR / "cpu_video_dashcam_summary_v2.csv"
    agg_df.to_csv(agg_csv, index=False)

    meta_info = {
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "cpu": platform.processor(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "openvino": ov.__version__,
        "canary_ref_50frames_ms": round(canary_ref_ms, 3),
        "max_canary_ratio_observed": round(float(sync_df["canary_ratio"].max()), 3),
        "min_canary_ratio_observed": round(float(sync_df["canary_ratio"].min()), 3),
        "all_runs_ac_plugged": bool(sync_df["power_plugged"].all() and vid_df["power_plugged"].all()),
    }
    (OUT_DIR / "step3_cpu_benchmark_meta.json").write_text(
        json.dumps(meta_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[DONE] Saved {vid_csv} and {agg_csv}.", flush=True)


if __name__ == "__main__":
    main()
