# TerraLens

TerraLens is a local machine learning workbench for classifying land cover from RGB satellite images. It lets students and reviewers explore a prediction, inspect the image regions that influence it, and measure how image degradation changes model performance. The shipped model and example gallery let reviewers run a demo without retraining.

## What to try

1. Open the gallery and choose a river or highway image. Compare the top prediction with the EuroSAT label.
2. Toggle the occlusion map to see how covering an image region changes its score. Compare the image with visually similar reference patches from the training set.
3. Apply haze, blur or reduced resolution. Compare the single-image result with the aggregate robustness results.

The interface also accepts a local JPEG, PNG or WebP image up to 5 MiB. The server runs on the same machine as the browser.

## Stack and architecture

Python, NumPy, Pillow and scikit-learn support preprocessing and training. A Python standard-library HTTP server serves a plain HTML, CSS and JavaScript interface and a JSON API. Inference reads the exported model and metadata from disk.

```text
landlab/         RGB preprocessing, color and texture features, training, inference
server.py        Local HTTP API, image validation, and model execution
web/             Gallery, predictions, occlusion map, and robustness views
data/artifacts/  Exported model, gallery, split manifest, and evaluation report
tools/           Reproducible data augmentation experiment
notebooks/       Evaluation notebook with saved outputs
tests/           Model, feature, and HTTP tests
```

The classifier uses multinomial logistic regression on handcrafted color and texture features, including HOG and local binary patterns. Temperature scaling calibrates its output on a separate validation split. Nearest neighbors use cosine similarity over standardized feature vectors. The occlusion map compares the leading class's score before and after replacing each grid cell.

## Installation

Use Python 3.10 or newer and Git. Replace `<repository-url>` with the clone URL when the repository is published. For a local copy, open PowerShell in the project directory.

```powershell
git clone '<repository-url>' terralens
cd terralens
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the application and open [TerraLens on port 8092](http://127.0.0.1:8092).

```powershell
.\.venv\Scripts\python.exe server.py
```

## Configuration

TerraLens uses command-line flags. The local demo requires no API keys or environment variables.

| Flag | Default | Purpose |
|---|---|---|
| `--port` | `8092` | HTTP port on the local machine |
| `--artifacts` | `data/artifacts` | Directory containing the model, metadata and example images |

The server binds to `127.0.0.1`. The bundled browser interface is in Russian.

## API example

With the server running, pick a bundled image and analyze it under synthetic haze.

```powershell
$base = 'http://127.0.0.1:8092'
$examples = Invoke-RestMethod "$base/api/examples"
$body = @{
    example_id = $examples.examples[0].id
    condition = 'haze'
} | ConvertTo-Json
$result = Invoke-RestMethod "$base/api/analyze" -Method Post -ContentType 'application/json' -Body $body
$result.predictions | Select-Object -First 3
```

The response includes ranked predictions, an occlusion map and neighboring training examples. Use `GET /api/overview` to compare the aggregate evaluation.

## Evaluation

The experiment uses 6,000 labeled RGB image patches from EuroSAT and a stratified split of 3,900 training, 900 validation and 1,200 test images. Hyperparameters and temperature are selected on validation data. The table reports results on the held-out test split. [Dataset provenance and archive checksum](data/PROVENANCE.md) · [Saved metrics](data/artifacts/overview.json)

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Class-frequency baseline | 10.00% | 1.82% |
| Color features | 73.58% | 73.22% |
| Color and texture features | **84.33%** | **84.25%** |

Temperature scaling reduced the expected calibration error on the clean test split from 3.93% to 1.95%. In a separate 600-image experiment, training with synthetic degradation raised accuracy on simulated haze from 25.00% to 78.33%. The stress results describe those simulated conditions. Evaluation on new geographic regions would require a spatially grouped split. [Augmentation results](data/augmentation-study.json) · [Methods](docs/METHODS.md) · [Exploratory notebook](notebooks/TerraLens.ipynb)

## Tests and reproduction

The tests cover image transformations, deterministic features, exported predictions, split integrity, and HTTP analysis and validation.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

The full EuroSAT RGB archive is needed only to retrain or regenerate the augmentation experiment. Download the archive linked in the provenance notes, verify the checksum, and place it at `.cache/EuroSAT_RGB.zip`. To save a new model for comparison, use a different output directory.

```powershell
.\.venv\Scripts\python.exe -m landlab.train --archive .cache/EuroSAT_RGB.zip --output .cache/terralens-retrained --seed 42
.\.venv\Scripts\python.exe -m tools.augmentation_study --archive .cache/EuroSAT_RGB.zip --output .cache/augmentation-recheck.json
```

EuroSAT attribution and the dataset license notice are included with the data. [EuroSAT license notice](data/LICENSE-EuroSAT.txt)
