import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from landlab.features import CLASSES, CONDITIONS, condition, descriptors, standard_image
from landlab.train import _hash, _metrics


PANEL_SEED = 91277
AUGMENTED_WEIGHTS = {"clear": 0.5, "haze": 1 / 6, "blur": 1 / 6, "lowres": 1 / 6}


def _read_image(archive, member):
    with Image.open(io.BytesIO(archive.read(member))) as source:
        image = standard_image(source)
    return image, hashlib.sha256(image.tobytes()).hexdigest()


def _panel(archive, records, per_class):
    blocked_members = {row["archive_member"] for row in records}
    seen_pixels = {row["pixel_sha256"] for row in records}
    by_class = defaultdict(list)
    for member in archive.namelist():
        path = PurePosixPath(member)
        if member not in blocked_members and path.parent.name in CLASSES and path.suffix.lower() in (".jpg", ".jpeg"):
            by_class[path.parent.name].append(member)

    images, metadata, labels = [], [], []
    rng = np.random.default_rng(PANEL_SEED)
    for label, name in enumerate(CLASSES):
        options = sorted(by_class[name])
        count = 0
        for index in rng.permutation(len(options)):
            filename = options[index]
            image, digest = _read_image(archive, filename)
            if digest in seen_pixels:
                continue
            seen_pixels.add(digest)
            metadata.append({"label": name, "archive_member": filename, "pixel_sha256": digest})
            images.append(image)
            labels.append(label)
            count += 1
            if count == per_class:
                break
        if count < per_class:
            raise ValueError(f"not enough eligible panel patches for {name}")
    return images, np.asarray(labels), metadata


def _encode(images, feature_index, condition_id):
    return np.stack([descriptors(condition(image, condition_id))[feature_index] for image in images])


def _fit(features, labels, strength, weights=None):
    scaling = StandardScaler().fit(features, sample_weight=weights)
    estimator = LogisticRegression(C=strength, max_iter=350, tol=1e-4)
    estimator.fit(scaling.transform(features), labels, sample_weight=weights)
    return scaling, estimator


def study(archive_path, artifacts, per_class):
    overview = json.loads((artifacts / "overview.json").read_text(encoding="utf-8"))
    digest = _hash(archive_path)
    if digest != overview["dataset"]["archive_sha256"]:
        raise ValueError("archive checksum differs from the serving dataset")
    with (artifacts / "split.csv").open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    selected = overview["selected_model"]
    strength = next(model["C"] for model in overview["models"] if model["id"] == selected)
    feature_index = 0 if selected == "color" else 1
    training = [row for row in records if row["split"] == "train"]
    labels = np.asarray([CLASSES.index(row["label"]) for row in training])
    train_images = []
    with ZipFile(archive_path) as archive:
        for row in training:
            image, pixel_hash = _read_image(archive, row["archive_member"])
            if pixel_hash != row["pixel_sha256"]:
                raise ValueError(f"manifest hash differs for {row['archive_member']}")
            train_images.append(image)
        panel, panel_labels, samples = _panel(archive, records, per_class)

    print("Encoding fixed training variants", flush=True)
    arrays = [_encode(train_images, feature_index, variant) for variant in AUGMENTED_WEIGHTS]
    fit_labels = np.tile(labels, len(arrays))
    weights = np.repeat(list(AUGMENTED_WEIGHTS.values()), len(labels))
    print("Fitting clean and augmented logistic regression", flush=True)
    fitted = (
        _fit(arrays[0], labels, strength),
        _fit(np.concatenate(arrays), fit_labels, strength, weights),
    )
    print("Evaluating on the independent patch panel", flush=True)
    results = []
    for variant in CONDITIONS:
        features = _encode(panel, feature_index, variant)
        scores = [
            _metrics(panel_labels, estimator.predict(scaling.transform(features)))
            for scaling, estimator in fitted
        ]
        results.append({"condition": variant, "clean_training": scores[0], "augmented_training": scores[1]})
    return {
        "dataset": overview["dataset"]["name"],
        "archive_sha256": digest,
        "panel_seed": PANEL_SEED,
        "previous_split_seed": overview["dataset"]["seed"],
        "panel_per_class": per_class,
        "panel_count": len(panel_labels),
        "clean_fit_count": len(labels),
        "augmented_fit_count": len(fit_labels),
        "augmented_fit_weight": float(weights.sum()),
        "features": selected,
        "C": strength,
        "training_weights": AUGMENTED_WEIGHTS,
        "scope": "Новый набор фрагментов EuroSAT с уникальными именами и RGB-хешами относительно исходного деления. Дымка, размытие и пониженное разрешение заданы искусственно.",
        "results": results,
        "panel": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".cache/EuroSAT_RGB.zip"))
    parser.add_argument("--artifacts", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--output", type=Path, default=Path("data/augmentation-study.json"))
    parser.add_argument("--per-class", type=int, default=60)
    args = parser.parse_args()
    if not 5 <= args.per_class <= 300:
        parser.error("--per-class must be between 5 and 300")
    with threadpool_limits(limits=4):
        report = study(args.archive, args.artifacts, args.per_class)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(report["results"], indent=2))


if __name__ == "__main__":
    main()
