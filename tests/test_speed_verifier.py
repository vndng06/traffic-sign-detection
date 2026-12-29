"""Unit tests for the 13-class Coarse-to-Fine Speed-Sign Verifier (YOLO11n-cls & YOLO26n-cls)."""
import sys
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import speed_verifier as sv


class TestSpeedVerifier(unittest.TestCase):
    def test_13_class_mapping_integrity(self):
        self.assertEqual(len(sv.SPEED_CLASS_IDS), 12)
        self.assertEqual(sv.NUM_CLASSES, 13)
        self.assertEqual(sv.OTHER_CLASS_IDX, 12)
        self.assertIn(57, sv.SPEED_CLASS_IDS)
        self.assertEqual(sv.DET_TO_CLS[57], sv.SPEED_10_CLS_IDX)
        self.assertEqual(len(sv.CLASS_LABELS), 13)
        self.assertEqual(len(sv.REAL_DEV_CLASS_INDICES), 12)
        self.assertNotIn(sv.SPEED_10_CLS_IDX, sv.REAL_DEV_CLASS_INDICES)
        for cid, idx in sv.DET_TO_CLS.items():
            self.assertEqual(sv.CLS_TO_DET[idx], cid)

    def test_qcvn41_synthetic_renderer(self):
        bg = np.full((80, 80, 3), 160, dtype=np.uint8)
        rng = np.random.default_rng(42)
        crop10 = sv.render_qcvn41_speed_sign("10", bg, rng)
        crop110 = sv.render_qcvn41_speed_sign("110", bg, rng)
        self.assertEqual(crop10.shape, (128, 128, 3))
        self.assertEqual(crop110.shape, (128, 128, 3))
        self.assertGreater(float(crop10.std()), 10.0)
        self.assertGreater(float(crop110.std()), 10.0)

    def test_both_architectures_identical_dry_run(self):
        i11 = sv.dry_run("yolo11n-cls")
        i26 = sv.dry_run("yolo26n-cls")
        self.assertEqual(i11["num_classes"], 13)
        self.assertEqual(i26["num_classes"], 13)
        self.assertEqual(i11["parameters"], i26["parameters"])
        self.assertTrue(i11["finite_gradients"] and i26["finite_gradients"])

    def test_policy_relabel_to_10_and_reject(self):
        preds = [
            {"image_id": 1, "category_id": 39, "bbox": [10, 10, 20, 28], "score": 0.70},  # 50 -> 10 km/h (cid 57)
            {"image_id": 1, "category_id": 39, "bbox": [40, 10, 12, 12], "score": 0.50},  # 50 -> bg reject
            {"image_id": 1, "category_id": 5, "bbox": [60, 10, 20, 20], "score": 0.80},   # non-speed -> untouched
        ]
        p0 = np.zeros(13, dtype=np.float32); p0[sv.SPEED_10_CLS_IDX] = 0.88
        p1 = np.zeros(13, dtype=np.float32); p1[sv.OTHER_CLASS_IDX] = 0.93; p1[sv.DET_TO_CLS[39]] = 0.07
        probs = {0: p0, 1: p1}

        rel_only, st1 = sv.apply_verifier_policy(preds, probs, mode="relabel_only", tau_relabel=0.60)
        self.assertEqual(len(rel_only), 3)
        self.assertEqual(rel_only[0]["category_id"], 57)
        self.assertEqual(rel_only[1]["category_id"], 39)
        self.assertEqual(rel_only[2]["category_id"], 5)
        self.assertEqual(st1["relabeled_to_10"], 1)

        rel_rej, st2 = sv.apply_verifier_policy(preds, probs, mode="relabel_reject", tau_relabel=0.60, tau_reject=0.85)
        self.assertEqual(len(rel_rej), 2)
        self.assertEqual(rel_rej[0]["category_id"], 57)
        self.assertEqual(rel_rej[1]["category_id"], 5)
        self.assertEqual(st2["rejected_bg"], 1)

    def test_zero_leakage_13_class_split_and_anti_shortcut(self):
        tr, dv_real, dv_s10 = sv.build_crop_records(
            max_other_train=100, max_other_dev=30,
            synth_10_train=60, synth_other_speed_train=10, synth_10_dev=15,
        )
        tr_cl = {r["cluster_id"] for r in tr if r["cluster_id"] >= 0}
        dv_cl = {r["cluster_id"] for r in dv_real + dv_s10 if r["cluster_id"] >= 0}
        self.assertFalse(tr_cl & dv_cl)
        self.assertTrue(all(not r["image"].startswith(("val/", "test/")) for r in tr + dv_real + dv_s10))
        self.assertEqual({r["cls_idx"] for r in tr}, set(range(13)))
        self.assertEqual({r["cls_idx"] for r in dv_real}, set(sv.REAL_DEV_CLASS_INDICES))
        self.assertEqual(len(dv_s10), 15)
        synth_counts = Counter(r["det_cid"] for r in tr if r["source"] == "synth_qcvn41")
        self.assertEqual(synth_counts[57], 60)
        for cid in sv.SPEED_CLASS_IDS:
            if cid != 57:
                self.assertEqual(synth_counts[cid], 10)


if __name__ == "__main__":
    unittest.main()
