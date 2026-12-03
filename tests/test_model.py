import csv
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from landlab.features import CLASSES, CONDITIONS, condition, descriptors, standard_image
from landlab.model import Lab


ARTIFACTS = Path(__file__).resolve().parents[1] / "data" / "artifacts"


class ImageFeatureTests(unittest.TestCase):
    def test_rgb_transform_and_descriptors_are_deterministic(self):
        values = (np.indices((32, 45)).sum(axis=0) % 2 * 255).astype(np.uint8)
        image = Image.fromarray(values)
        prepared = standard_image(image)
        self.assertEqual(prepared.size, (64, 64))
        self.assertEqual(prepared.mode, "RGB")
        color, texture = descriptors(prepared)
        self.assertTrue(np.isfinite(texture).all())
        np.testing.assert_array_equal(color, texture[:len(color)])
        for variant in CONDITIONS:
            with self.subTest(variant=variant):
                np.testing.assert_array_equal(condition(image, variant), condition(image, variant))
        self.assertLess(np.asarray(condition(image, "blur")).std(), np.asarray(prepared).std())
        with self.assertRaises(ValueError):
            condition(image, "unsupported")


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(ARTIFACTS)

    def test_manifest_keeps_pixels_in_one_split(self):
        with (ARTIFACTS / "split.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len({row["pixel_sha256"] for row in rows}), len(rows))
        self.assertEqual(Counter(row["split"] for row in rows), self.lab.overview["dataset"]["counts"])
        self.assertEqual({row["label"] for row in rows}, set(CLASSES))
        matrix = np.asarray(self.lab.overview["confusion"])
        self.assertEqual(matrix.shape, (len(CLASSES), len(CLASSES)))
        self.assertEqual(matrix.sum(), self.lab.overview["dataset"]["counts"]["test"])
        self.assertEqual(matrix.trace() / matrix.sum(), self.lab.overview["calibration"]["accuracy"])

    def test_gallery_prediction_matches_export_and_explanation_is_bounded(self):
        sample = self.lab.examples[0]
        with Image.open(ARTIFACTS / "images" / f"{sample['id']}.jpg") as image:
            result = self.lab.predict(image)
        self.assertEqual(result["label"], sample["predicted"])
        self.assertAlmostEqual(result["confidence"], sample["confidence"], places=5)
        scores = [item["probability"] for item in result["predictions"]]
        self.assertAlmostEqual(sum(scores), 1.0, places=5)
        self.assertEqual(scores, sorted(scores, reverse=True))
        map_values = np.asarray(result["heatmap"])
        self.assertEqual(map_values.shape, (8, 8))
        self.assertTrue(np.isfinite(map_values).all())
        self.assertLessEqual(np.abs(map_values).max(), 1.0)
        neighbors = result["neighbors"]
        self.assertEqual(len(neighbors), 6)
        self.assertTrue(all(item["id"].startswith("ref-") for item in neighbors))
        self.assertTrue(all(0 <= item["similarity"] <= 1 for item in neighbors))


if __name__ == "__main__":
    unittest.main()
