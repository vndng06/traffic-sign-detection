import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_v2_weather_external import (
    load_phenikaa_rain_22,
    load_roadbuddy_combined,
    score_subset,
)


class WeatherExternalEvalTests(unittest.TestCase):
    def test_phenikaa_rain_22_and_roadbuddy_counts(self):
        rain = load_phenikaa_rain_22()
        self.assertEqual(len(rain), 22)
        known = [b for it in rain for _, b in it["boxes"] if b[4] >= 0]
        outside = [b for it in rain for _, b in it["boxes"] if b[4] == -2]
        self.assertEqual(len(known), 9)
        self.assertEqual(len(outside), 6)

        rb = load_roadbuddy_combined()
        night = [x for x in rb if x["group"] == "night"]
        wet = [x for x in rb if x["group"] == "wet_road"]
        self.assertEqual(len(night), 98)
        self.assertEqual(len(wet), 56)
        self.assertEqual(sum(1 for x in night for _, b in x["boxes"] if b[4] >= 0), 105)
        self.assertEqual(sum(1 for x in wet for _, b in x["boxes"] if b[4] >= 0), 152)

    def test_score_subset_track_first_hit_and_uncertain_mask(self):
        subset = [
            {
                "uid": "c_0",
                "clip": "c",
                "source": "s",
                "frame_order": 0,
                "width": 1280,
                "height": 720,
                "boxes": [("t1", [100, 100, 116, 116, 15]), ("u1", [300, 300, 340, 340, -1])],
            },
            {
                "uid": "c_1",
                "clip": "c",
                "source": "s",
                "frame_order": 1,
                "width": 1280,
                "height": 720,
                "boxes": [("t1", [100, 100, 150, 150, 15])],
            },
        ]
        preds = {
            "c_0": [[302, 302, 338, 338, 2, 0.80]],  # hits uncertain -1 only -> ignored in class mode
            "c_1": [[102, 102, 148, 148, 15, 0.90]],  # hits track t1 at step 1
        }
        res_cls = score_subset(subset, preds, localization=False, conf=0.275)
        self.assertEqual((res_cls["tp"], res_cls["fp"], res_cls["fn"]), (1, 0, 1))
        self.assertEqual(res_cls["ignored_predictions"], 1)
        self.assertEqual((res_cls["tracks"], res_cls["hit_tracks"], res_cls["mean_first_hit_step"]), (1, 1, 1.0))
        self.assertEqual((res_cls["gt_8_16"], res_cls["tp_8_16"]), (1, 0))

        res_loc = score_subset(subset, preds, localization=True, conf=0.275)
        self.assertEqual((res_loc["tp"], res_loc["fp"], res_loc["fn"]), (2, 0, 1))
        self.assertEqual((res_loc["tracks"], res_loc["hit_tracks"]), (2, 2))


if __name__ == "__main__":
    unittest.main()
