import numpy as np
from PIL import Image, ImageFilter, ImageOps


SIZE = 64
CLASSES = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)
CONDITIONS = {
    "clear": "Исходное изображение",
    "haze": "Дымка",
    "blur": "Гауссово размытие",
    "lowres": "16×16 пикселей",
}


def standard_image(image):
    return ImageOps.exif_transpose(image).convert("RGB").resize(
        (SIZE, SIZE), Image.Resampling.BILINEAR
    )


def condition(image, condition_id):
    if condition_id not in CONDITIONS:
        raise ValueError("unknown image condition")
    image = standard_image(image)
    if condition_id == "haze":
        axis = np.linspace(-1, 1, SIZE, dtype=np.float32)
        density = (0.30 + 0.24 * np.exp(-2 * (axis[:, None] + 0.50 * axis[None, :]) ** 2))
        sky = np.asarray([234, 238, 240], dtype=np.float32)
        pixels = np.asarray(image, dtype=np.float32)
        cloudy = pixels * (1 - density[..., None]) + sky * density[..., None]
        return Image.fromarray(np.rint(cloudy).astype(np.uint8))
    if condition_id == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2))
    if condition_id == "lowres":
        return image.resize((16, 16), Image.Resampling.BOX).resize(
            (SIZE, SIZE), Image.Resampling.BILINEAR
        )
    return image


def _grid(array, count):
    width = SIZE // count
    return (
        array.reshape(count, width, count, width, *array.shape[2:])
        .swapaxes(1, 2)
        .reshape(count * count, width * width, *array.shape[2:])
    )


def _hist(values, bins):
    indices = np.minimum(np.maximum((values * bins).astype(np.int32), 0), bins - 1)
    return np.bincount(indices.ravel(), minlength=bins) / indices.size


def _color(pixels):
    cells = _grid(pixels, 4)
    flat = pixels.reshape(-1, 3)
    bright = pixels.max(axis=2)
    chroma = bright - pixels.min(axis=2)
    saturation = np.divide(chroma, bright, out=np.zeros_like(bright), where=bright > 0)
    greenness = (2 * pixels[:, :, 1] - pixels[:, :, 0] - pixels[:, :, 2] + 2) / 4
    return np.concatenate([
        flat.mean(axis=0),
        flat.std(axis=0),
        cells.mean(axis=1).ravel(),
        *[_hist(channel, 12) for channel in pixels.transpose(2, 0, 1)],
        _hist(bright, 12), _hist(saturation, 12), _hist(greenness, 16),
    ])


def _hist_by_cell(values, bins, cells, weights=None):
    codes = _grid(values, cells)
    indices = codes + bins * np.arange(len(codes))[:, None]
    weights = None if weights is None else _grid(weights, cells).ravel()
    return np.bincount(indices.ravel(), weights=weights, minlength=len(codes) * bins).reshape(-1, bins)


def _hog(angles, magnitude, cells):
    bins = 9
    position = angles * (bins / np.pi)
    lower = position.astype(np.int32)
    fraction = position - lower
    hist = _hist_by_cell(lower % bins, bins, cells, magnitude * (1 - fraction))
    hist += _hist_by_cell((lower + 1) % bins, bins, cells, magnitude * fraction)
    hist /= np.maximum(1e-5, np.linalg.norm(hist, axis=1, keepdims=True))
    np.minimum(hist, 0.2, out=hist)
    hist /= np.maximum(1e-5, np.linalg.norm(hist, axis=1, keepdims=True))
    return hist.ravel()


def _lbp(gray):
    pad = np.pad(gray, 1, mode="edge")
    neighbors = np.asarray([
        pad[row:row + SIZE, col:col + SIZE] >= gray
        for row, col in ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
    ])
    transitions = (neighbors != np.roll(neighbors, 1, axis=0)).sum(axis=0)
    pattern = np.where(transitions <= 2, neighbors.sum(axis=0), 9)
    return (_hist_by_cell(pattern, 10, 4) / 256).ravel()


def descriptors(image):
    pixels = np.asarray(image, dtype=np.float32) / 255
    color = _color(pixels).astype(np.float32)
    gray = pixels @ np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
    dy, dx = np.gradient(gray)
    magnitude = np.hypot(dx, dy)
    angle = np.remainder(np.arctan2(dy, dx), np.pi)
    gradients = _grid(magnitude, 4)
    smoothness = _grid(gray, 4)
    texture = np.concatenate([
        color, _hog(angle, magnitude, 4), _hog(angle, magnitude, 2), _lbp(gray),
        gradients.mean(axis=1), gradients.std(axis=1), smoothness.std(axis=1),
    ]).astype(np.float32)
    return color, texture
