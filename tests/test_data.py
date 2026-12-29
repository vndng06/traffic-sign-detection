import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import build_v2_dataset as v2data
import eda
import preprocess
import verify_processed as verify
import verify_v2_dataset as v2verify


class DataTests(unittest.TestCase):
    def test_reframe_and_paste_on_post(self):
        frame = preprocess.np.full((360, 640, 3), 125, dtype="uint8")
        labels = [preprocess.Box(55, .5, .5, .04, .08)]
        image, boxes, left, width = v2data.reframe("seed", frame, labels)
        self.assertAlmostEqual((boxes[0].xc*width+left)/640, .5)
        self.assertEqual(boxes[0].yc, .5)
        donor = frame.copy()
        donor[:, :320] = 0
        sign = preprocess.Box(22, .5, .5, .15, .20)
        pole = preprocess.np.full((34, 3, 3), 90, dtype="uint8")
        with self.assertRaisesRegex(ValueError, "Overlap"):
            v2data.paste(image, boxes, -1, "post", donor, sign, pole, (round(boxes[0].xc*144), 37))
        with self.assertRaisesRegex(ValueError, "Invalid placement"):
            v2data.paste(image, boxes, -1, "post", donor, preprocess.Box(57, .5, .5, .15, .20), pole, (20, 45))
        edges = v2data.paste(image, boxes, -1, "post", donor, sign, pole, (20, 45))
        saved = v2data.parse(v2data.encode(boxes))
        self.assertEqual([t.class_id for t in saved], [55, 22])
        self.assertEqual(v2data.edges(saved[-1], image.shape[1], 544), edges)

    def test_copy_paste_keeps_other_labels_and_rejects_overlap(self):
        frame = preprocess.np.full((480, 640, 3), 128, dtype="uint8")
        sign = preprocess.Box(62, .5, .5, .1, .1)
        anchor = preprocess.Box(2, .5, .5, .025, .032)
        light = preprocess.Box(55, .7, .4, .03, .05)
        for mode, ids in (("replace", [62, 55]), ("above", [2, 55, 62])):
            out, data, left, width = v2data.compose(frame, [anchor, light], 0, frame, sign, mode, "test")
            labels = v2data.parse(data)
            self.assertEqual([b.class_id for b in labels], ids)
            self.assertAlmostEqual(labels[1].xc, (.7*640-left)/width)
            self.assertAlmostEqual(labels[1].yc, .4)
            self.assertAlmostEqual(v2data.size(labels[ids.index(62)], out.shape[1], 544), 15)
        blocked = preprocess.Box(55, .5, .47, .03, .02)
        with self.assertRaisesRegex(ValueError, "Overlap"):
            v2data.compose(frame, [anchor, blocked], 0, frame, sign, "above", "test")

    def test_padded_scene_round_trip(self):
        boxes = [preprocess.Box(77, .4, .45, .04, .04), preprocess.Box(55, .9, .6, .03, .06)]
        scene = dict(width=640, height=361, resized_w=320, resized_h=181,
                     left=111, top=60, right=209, bottom=120, boxes=boxes, target_index=0)
        data, _ = v2data.transform(scene)
        sign, light = v2data.parse(data)
        self.assertEqual((sign.class_id, light.class_id), (77, 55))
        self.assertAlmostEqual(light.xc * 640, 399)
        self.assertAlmostEqual(light.h * 361, 10.86)
        self.assertAlmostEqual(sign.yc * 361, 141.45)
        self.assertLess(scene["max_error_px"], 1e-6)
        frame = preprocess.np.zeros((361, 640, 3), dtype="uint8")
        frame[:100, :100] = 255
        out = v2data.pad(frame, scene)
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(out[62, 113, 0], 255)
        self.assertEqual(out[230, 420, 0], 0)
        self.assertEqual(v2verify.reviewed_for_index(v2verify.VN_FINAL_SHA), v2verify.VN_FINAL)

    def test_preserve_raw_and_existing_output(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "existing"
            out.mkdir()
            keep = out / "keep"
            keep.write_bytes(b"unchanged")
            for target, error in ((raw / "dataset", ValueError), (raw.parent, ValueError),
                                  (out, FileExistsError)):
                with self.assertRaises(error):
                    preprocess.run_preprocess(raw, target, 6, 6, 400, 95, 42, 1)
            self.assertEqual(keep.read_bytes(), b"unchanged")

    def test_invalid_hash_distance(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            raw = Path(tmp) / "raw"
            with self.assertRaisesRegex(ValueError, "pHash"):
                preprocess.run_preprocess(raw, out, 6, -1, 400, 95, 42, 1)
            with self.assertRaisesRegex(ValueError, "pHash"):
                eda.run_eda(raw, out, 1, -1)
            with self.assertRaisesRegex(ValueError, "pHash"):
                verify.run_verification(raw, Path(tmp) / "processed", out, 6, -1, 1)
            self.assertFalse(out.exists())

    def test_hash_detects_label_edit_without_count_change(self):
        with TemporaryDirectory() as tmp:
            raw = Path(tmp)
            for split in verify.SPLITS:
                (raw / split / "images").mkdir(parents=True)
            (raw / "classid.csv").touch()
            label = raw / "label.txt"
            label.write_bytes(b"one")
            baseline = {"total_images": 0, "splits": {s: {"total_images": 0} for s in verify.SPLITS},
                        "raw_sha256": eda.raw_sha256(raw)}
            self.assertTrue(verify.verify_raw_untouched(raw, baseline)["passed"])
            label.write_bytes(b"two")
            self.assertFalse(verify.verify_raw_untouched(raw, baseline)["passed"])

    def test_missing_manifest_fails(self):
        for manifest in (None, verify.pd.DataFrame({"stem": ["0001"]})):
            result = verify.verify_crop_bbox_alignment(ROOT, ROOT, ROOT, manifest, verify.pd.DataFrame(), 6)
            self.assertFalse(result["passed"])

    def test_manifest_rejects_wrong_source_and_crop(self):
        raw = ROOT / "data/raw/dataset"
        processed = ROOT / "data/processed"
        manifest = verify.pd.read_csv(processed / "split_manifest.csv", nrows=1,
                                      dtype={"stem": str, "orig_stem": str})
        for field, value, message in (("orig_md5", "0" * 32, "Source MD5"),
                                       ("orig_split", "..", "Invalid source"),
                                       ("new_w", 0, "Invalid crop")):
            changed = manifest.assign(**{field: value})
            with self.assertRaisesRegex(ValueError, message):
                verify.verify_crop_bbox_alignment(raw, processed, ROOT, changed, verify.pd.DataFrame(), 6)

    def test_metadata_matches_generator(self):
        raw = ROOT / "data" / "raw"
        classes, _ = preprocess.load_and_clean_classes(raw, raw / "dataset")
        check, _, vn = verify.verify_yaml_and_metadata(ROOT / "data" / "processed")
        self.assertTrue(check["passed"], check["issues"])
        self.assertEqual(classes.set_index("ID")["classes-vn"].to_dict(), vn)
        self.assertEqual(len(eda.FLIP_SENSITIVE_CLASS_IDS), 20)
        self.assertNotIn(77, eda.FLIP_SENSITIVE_CLASS_IDS)
