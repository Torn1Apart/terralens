import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import CLASSES, CONDITIONS, condition, descriptors, standard_image
from .model import softmax, unit_rows


SEED = 42
MAX_FILE = 1_000_000
ORDER = np.arange(len(CLASSES))
SOURCE = "https://zenodo.org/records/7711810"


@dataclass
class Patch:
    filename: str
    label: int
    digest: str
    image: Image.Image


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_patches(archive, per_class, rng):
    by_class = defaultdict(list)
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.parent.name in CLASSES and path.suffix.lower() in (".jpg", ".jpeg"):
            if not info.is_dir() and 0 < info.file_size <= MAX_FILE:
                by_class[path.parent.name].append(info.filename)
    groups = defaultdict(list)
    for label, name in enumerate(CLASSES):
        candidates = sorted(by_class[name])
        if len(candidates) < per_class:
            raise ValueError(f"{name} has only {len(candidates)} eligible files; requested {per_class}")
        for i in rng.permutation(len(candidates))[:per_class]:
            filename = candidates[i]
            with Image.open(io.BytesIO(archive.read(filename))) as image:
                image = standard_image(image)
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            groups[digest].append(Patch(filename, label, digest, image))
    split_by_label = defaultdict(list)
    for group in groups.values():
        if len({patch.label for patch in group}) != 1:
            continue
        patch = group[0]
        split_by_label[patch.label].append(patch)
    splits = {"train": [], "validation": [], "test": []}
    for label in ORDER:
        patches = split_by_label[label]
        if len(patches) < 20:
            raise ValueError(f"{CLASSES[label]} has too few examples after removing duplicates")
        shuffled = [patches[i] for i in rng.permutation(len(patches))]
        train_end = int(0.65 * len(patches))
        validation_end = int(0.80 * len(patches))
        splits["train"].extend(shuffled[:train_end])
        splits["validation"].extend(shuffled[train_end:validation_end])
        splits["test"].extend(shuffled[validation_end:])
    removed = len(CLASSES) * per_class - sum(map(len, splits.values()))
    return splits, removed


def _encode(patches, condition_id="clear"):
    color, texture = zip(*(descriptors(condition(patch.image, condition_id)) for patch in patches))
    return np.stack(color), np.stack(texture)


def _labels(patches):
    return np.asarray([patch.label for patch in patches])


def _metrics(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=ORDER, average="macro", zero_division=0)),
    }


def _fit(splits, labels, feature_index):
    fit = StandardScaler().fit(splits["train"][feature_index])
    mean = fit.mean_.astype(np.float32)
    scale = fit.scale_.astype(np.float32)
    training = (splits["train"][feature_index] - mean) / scale
    validation = (splits["validation"][feature_index] - mean) / scale
    best_key = (-1, -1, 0)
    best = None
    for strength in (0.10, 0.40, 1.60):
        model = LogisticRegression(C=strength, max_iter=350, tol=1e-4).fit(training, labels["train"])
        weights = model.coef_.T.astype(np.float32)
        bias = model.intercept_.astype(np.float32)
        values = _metrics(labels["validation"], (validation @ weights + bias).argmax(axis=1))
        key = (values["macro_f1"], values["accuracy"], -strength)
        if key > best_key:
            best_key = key
            best = {
                "mean": mean, "scale": scale, "weights": weights, "bias": bias,
                "validation": values, "strength": strength, "index": feature_index,
            }
    return best


def _scores(model, features):
    return ((features[model["index"]] - model["mean"]) / model["scale"]) @ model["weights"] + model["bias"]


def _nll(labels, probabilities):
    return float(-np.log(np.maximum(1e-10, probabilities[np.arange(len(labels)), labels])).mean())


def _ece(labels, probabilities):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    bins = np.minimum(9, (confidence * 10).astype(int))
    error = 0
    for index in range(10):
        same_bin = bins == index
        if same_bin.any():
            error += same_bin.mean() * abs(float(confidence[same_bin].mean()) - float(correct[same_bin].mean()))
    return float(error)


def _classes(labels, prediction):
    precision, recall, f1, supports = precision_recall_fscore_support(
        labels, prediction, labels=ORDER, zero_division=0
    )
    return [
        {"label": name, "precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
        for name, p, r, f, n in zip(CLASSES, precision, recall, f1, supports)
    ]


def _selective(actual, probabilities):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == actual
    output = []
    for threshold in (0.0, 0.40, 0.55, 0.70, 0.80, 0.90):
        accepted = confidence >= threshold
        count = int(accepted.sum())
        output.append({
            "threshold": threshold,
            "coverage": count / len(accepted),
            "accuracy": float(correct[accepted].mean()) if count else None,
            "accepted": count,
        })
    return output


def _gallery(labels, probabilities):
    prediction = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    indices = []
    for label in ORDER:
        row = np.flatnonzero(labels == label)
        right = row[prediction[row] == label]
        wrong = row[prediction[row] != label]
        candidates = np.argsort(-confidence[row], kind="stable")
        chosen = [int(right[confidence[right].argmax()])] if len(right) else []
        if len(wrong):
            chosen.append(int(wrong[confidence[wrong].argmax()]))
        for i in row[candidates]:
            if len(chosen) >= 3:
                break
            if i not in chosen:
                chosen.append(int(i))
        indices.extend(chosen)
    return indices


def _write_csv(path, patches):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "label", "archive_member", "pixel_sha256"])
        for split, rows in patches.items():
            writer.writerows((split, CLASSES[row.label], row.filename, row.digest) for row in rows)


def train(archive_path, output, per_class, seed=SEED):
    rng = np.random.default_rng(seed)
    with ZipFile(archive_path) as archive:
        patches, removed = load_patches(archive, per_class, rng)
        print("Preparing features", flush=True)
        matrices = {key: _encode(value) for key, value in patches.items()}
        labels = {key: _labels(value) for key, value in patches.items()}
        print("Training logistic baselines", flush=True)
        choices = {
            "color": _fit(matrices, labels, 0),
            "texture": _fit(matrices, labels, 1),
        }
        selected = max(choices, key=lambda key: (
            choices[key]["validation"]["macro_f1"], choices[key]["validation"]["accuracy"]
        ))
        model = choices[selected]
        validation_scores = _scores(model, matrices["validation"])
        optimal = minimize_scalar(
            lambda log_t: _nll(labels["validation"], softmax(validation_scores, float(np.exp(log_t)))),
            bounds=(-2.3, 2.3), method="bounded",
        )
        temperature = float(np.exp(optimal.x))
        before = softmax(_scores(model, matrices["test"]))
        after = softmax(_scores(model, matrices["test"]), temperature)
        actual = labels["test"]
        prediction = after.argmax(axis=1)
        dummy = DummyClassifier(strategy="prior").fit(matrices["train"][0], labels["train"])
        models = [{"id": "dummy", "name": "Частоты классов", **_metrics(actual, dummy.predict(matrices["test"][0]))}]
        for model_id, label in (("color", "Цвет"), ("texture", "Цвет и текстура")):
            candidate = choices[model_id]
            result = _scores(candidate, matrices["test"]).argmax(axis=1)
            models.append({
                "id": model_id, "name": label, **_metrics(actual, result),
                "validation_macro_f1": candidate["validation"]["macro_f1"], "C": candidate["strength"],
            })
        print("Evaluating fixed perturbations on test", flush=True)
        robustness = []
        for condition_id, label in CONDITIONS.items():
            features = matrices["test"] if condition_id == "clear" else _encode(patches["test"], condition_id)
            probabilities = softmax(_scores(model, features), temperature)
            robustness.append({
                "id": condition_id, "name": label,
                **_metrics(actual, probabilities.argmax(axis=1)),
                "mean_confidence": float(probabilities.max(axis=1).mean()),
            })

        print("Exporting gallery and reference bank", flush=True)
        img_dir = output / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        example_ids = _gallery(actual, after)
        examples = []
        for number, i in enumerate(example_ids):
            image_id = f"sat-{number:04}"
            patch = patches["test"][i]
            (img_dir / f"{image_id}.jpg").write_bytes(archive.read(patch.filename))
            examples.append({
                "id": image_id, "label": CLASSES[patch.label],
                "predicted": CLASSES[prediction[i]], "confidence": float(after[i, prediction[i]]),
            })
        reference_indices = np.concatenate([
            np.flatnonzero(labels["train"] == label)[:18] for label in ORDER
        ])
        references = (
            matrices["train"][model["index"]][reference_indices] - model["mean"]
        ) / model["scale"]
        reference_ids = [f"ref-{number:04}" for number in range(len(reference_indices))]
        for image_id, i in zip(reference_ids, reference_indices):
            patch = patches["train"][i]
            (img_dir / f"{image_id}.jpg").write_bytes(archive.read(patch.filename))

    np.savez_compressed(
        output / "model.npz",
        **{key: model[key] for key in ("mean", "scale", "weights", "bias")},
        references=unit_rows(references),
        reference_ids=np.asarray(reference_ids),
        reference_labels=labels["train"][reference_indices],
    )
    overview = {
        "dataset": {
            "name": "EuroSAT RGB",
            "source_url": SOURCE,
            "archive_sha256": _hash(archive_path),
            "counts": {key: len(value) for key, value in patches.items()},
            "seed": seed, "requested_per_class": per_class, "exact_duplicates_removed": removed,
            "grouping": "Стратификация по классу после удаления дубликатов RGB. Деление выполнено по фрагментам.",
            "split_file": "split.csv",
        },
        "classes": list(CLASSES),
        "models": models,
        "selected_model": selected,
        "calibration": {
            "temperature": temperature,
            "accuracy": float(accuracy_score(actual, prediction)),
            "ece_before": _ece(actual, before),
            "ece_after": _ece(actual, after),
            "nll_before": _nll(actual, before),
            "nll_after": _nll(actual, after),
            "bins": 10,
        },
        "confusion": confusion_matrix(actual, prediction, labels=ORDER).tolist(),
        "class_metrics": _classes(actual, prediction),
        "robustness": robustness,
        "selective": _selective(actual, after),
        "examples": examples,
    }
    _write_csv(output / "split.csv", patches)
    (output / "overview.json").write_text(
        json.dumps(overview, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return overview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".cache/EuroSAT_RGB.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--per-class", type=int, default=600)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if not 32 <= args.per_class <= 2000:
        parser.error("--per-class must be between 32 and 2,000")
    with threadpool_limits(limits=4):
        overview = train(args.archive, args.output, args.per_class, args.seed)
    print(json.dumps(overview["models"], ensure_ascii=True, indent=2))
    print(f"Selected {overview['selected_model']}; exported to {args.output}")


if __name__ == "__main__":
    main()
