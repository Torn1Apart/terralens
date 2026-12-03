import json
from pathlib import Path

import numpy as np
from PIL import Image

from .features import SIZE, condition, descriptors, standard_image


def softmax(scores, temperature=1.0):
    values = scores / temperature
    values = np.exp(values - values.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def unit_rows(features):
    return features / np.maximum(1e-12, np.linalg.norm(features, axis=-1, keepdims=True))


class Lab:
    def __init__(self, artifact_dir: Path):
        artifact_dir = Path(artifact_dir)
        self.overview = json.loads((artifact_dir / "overview.json").read_text(encoding="utf-8"))
        self.examples = self.overview["examples"]
        self.labels = self.overview["classes"]
        self.feature_type = 0 if self.overview["selected_model"] == "color" else 1
        self.temperature = self.overview["calibration"]["temperature"]
        with np.load(artifact_dir / "model.npz", allow_pickle=False) as model:
            self.mean = model["mean"]
            self.scale = model["scale"]
            self.weights = model["weights"]
            self.bias = model["bias"]
            self.references = model["references"]
            self.reference_ids = model["reference_ids"]
            self.reference_labels = model["reference_labels"]

    def _describe(self, image):
        values = descriptors(image)[self.feature_type]
        return (values - self.mean) / self.scale

    def _scores(self, transformed):
        return softmax(transformed @ self.weights + self.bias, self.temperature)

    def _occlude(self, image, winner, probability):
        pixels = np.asarray(image)
        fill = np.rint(np.median(pixels.reshape(-1, 3), axis=0)).astype(np.uint8)
        patch = SIZE // 8
        rows = []
        for y in range(0, SIZE, patch):
            for x in range(0, SIZE, patch):
                changed = pixels.copy()
                changed[y:y + patch, x:x + patch] = fill
                rows.append(self._describe(Image.fromarray(changed)))
        changed_probabilities = self._scores(np.asarray(rows))[:, winner]
        delta = (probability - changed_probabilities).reshape(8, 8)
        scale = float(np.abs(delta).max())
        heatmap = delta / scale if scale > 1e-7 else np.zeros_like(delta)
        return heatmap.round(4).tolist(), scale

    def predict(self, image: Image.Image):
        image = standard_image(image)
        transformed = self._describe(image)
        probabilities = self._scores(transformed)
        order = np.argsort(-probabilities, kind="stable")
        winner = int(order[0])
        winning_probability = float(probabilities[winner])
        heatmap, scale = self._occlude(image, winner, winning_probability)
        similarity = np.clip((self.references @ unit_rows(transformed) + 1) / 2, 0, 1)
        near = np.argsort(-similarity, kind="stable")[:6]
        return {
            "label": self.labels[winner],
            "confidence": winning_probability,
            "predictions": [
                {"label": self.labels[i], "probability": float(probabilities[i])} for i in order
            ],
            "neighbors": [
                {"id": str(self.reference_ids[i]), "label": self.labels[self.reference_labels[i]],
                 "similarity": float(similarity[i])}
                for i in near
            ],
            "heatmap": heatmap,
            "heatmap_scale": scale,
        }
