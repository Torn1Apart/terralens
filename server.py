import argparse
import base64
import binascii
import io
import json
import re
import sys
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

try:
    from PIL import Image, ImageOps, UnidentifiedImageError
    from landlab.model import Lab, condition
except ModuleNotFoundError as error:
    sys.exit(f"{error}. Install dependencies with: python -m pip install -r requirements.txt")


ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_REQUEST_BYTES = (MAX_IMAGE_BYTES * 4 + 2) // 3 + 4096
CONDITIONS = {"clear", "haze", "blur", "lowres"}
IMAGE_TYPES = {"JPEG", "PNG", "WEBP"}
MIME = {".html": "text/html", ".js": "text/javascript", ".css": "text/css",
        ".svg": "image/svg+xml", ".jpg": "image/jpeg", ".png": "image/png",
        ".webp": "image/webp", ".ico": "image/x-icon", ".woff2": "font/woff2"}


class BadInput(ValueError):
    pass


def read_image(blob):
    if not 0 < len(blob) <= MAX_IMAGE_BYTES:
        raise BadInput("Выбери изображение размером до 5 МиБ.")
    try:
        with Image.open(io.BytesIO(blob)) as image:
            if image.format not in IMAGE_TYPES:
                raise BadInput("Поддерживаются изображения JPG, PNG и WebP.")
            if getattr(image, "n_frames", 1) != 1:
                raise BadInput("Выбери изображение с одним кадром.")
            if min(image.size) < 16 or max(image.size) > 4096 or image.width * image.height > 12_000_000:
                raise BadInput("Нужен снимок от 16 пикселей по каждой стороне. Максимум 4096 пикселей по стороне и 12 Мп.")
            adjusted = ImageOps.exif_transpose(image)
            if "A" in adjusted.getbands() or "transparency" in adjusted.info:
                raise BadInput("Для анализа нужен RGB-снимок без прозрачности.")
            return adjusted.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise BadInput("Не удалось открыть изображение. Проверь формат и целостность файла.") from error


def image_uri(image):
    output = io.BytesIO()
    image.save(output, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


class Workspace:
    def __init__(self, artifact_dir):
        self.images = artifact_dir / "images"
        self.lab = Lab(artifact_dir)
        self.examples = {item["id"]: item for item in self.lab.examples}
        study_path = artifact_dir.parent / "augmentation-study.json"
        self.augmentation = None
        if study_path.is_file():
            study = json.loads(study_path.read_bytes())
            self.augmentation = {key: value for key, value in study.items() if key != "panel"}
        self.jobs = threading.BoundedSemaphore(2)

    def analyze(self, body):
        if not isinstance(body, dict) or set(body) - {"example_id", "image", "condition"}:
            raise BadInput("Ожидается объект с example_id или image и необязательным condition.")
        mode = body.get("condition", "clear")
        if not isinstance(mode, str) or mode not in CONDITIONS:
            raise BadInput("Выбери исходный снимок, дымку, размытие или низкое разрешение.")
        if ("example_id" in body) == ("image" in body):
            raise BadInput("Выбери либо снимок из каталога, либо свой файл.")
        metadata = {}
        if "example_id" in body:
            name = body["example_id"]
            if not isinstance(name, str) or name not in self.examples:
                raise BadInput("Снимок не найден в каталоге.")
            source = (self.images / f"{name}.jpg").read_bytes()
            metadata = {"example_id": name, "label": self.examples[name]["label"]}
        else:
            encoded = body["image"]
            if not isinstance(encoded, str) or len(encoded) > MAX_REQUEST_BYTES:
                raise BadInput("Пришли изображение в Base64 размером до 5 МиБ.")
            try:
                source = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as error:
                raise BadInput("Не удалось прочитать изображение из запроса.") from error
        image = read_image(source)
        image = image.resize((64, 64), Image.Resampling.BILINEAR)
        image = condition(image, mode)
        result = self.lab.predict(image)
        result.pop("label", None)
        return {**result, **metadata, "condition": mode, "image_url": image_uri(image)}


class Handler(BaseHTTPRequestHandler):
    server_version = "TerraLens/1"

    def __init__(self, *args, app, **kwargs):
        self.app = app
        super().__init__(*args, **kwargs)

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def respond(self, status, data, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        return self.respond(status, data, "application/json; charset=utf-8")

    def serve_file(self, path, base):
        try:
            path = (base / path).resolve()
            if not path.is_relative_to(base.resolve()) or not path.is_file() or path.suffix not in MIME:
                return self.json(404, {"error": "Файл не найден."})
            data = path.read_bytes()
        except (OSError, ValueError, RuntimeError):
            return self.json(404, {"error": "Файл не найден."})
        self.respond(200, data, MIME[path.suffix])

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/health":
            return self.json(200, {"status": "ok", "examples": len(self.app.examples)})
        if route == "/api/overview":
            return self.json(200, self.app.lab.overview)
        if route == "/api/examples":
            return self.json(200, {"examples": self.app.lab.examples})
        if route == "/api/augmentation" and self.app.augmentation is not None:
            return self.json(200, self.app.augmentation)
        if match := re.fullmatch(r"/api/images/([a-z]+-\d+\.jpg)", route):
            return self.serve_file(match[1], self.app.images)
        if route == "/":
            return self.serve_file("index.html", WEB)
        if route.startswith("/api/"):
            return self.json(404, {"error": "Маршрут не найден."})
        return self.serve_file(route.lstrip("/"), WEB)

    def do_POST(self):
        if urlsplit(self.path).path != "/api/analyze":
            return self.json(404, {"error": "Маршрут не найден."})
        if self.headers.get_content_type() != "application/json":
            return self.json(415, {"error": "Используй Content-Type application/json."})
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.json(411, {"error": "Укажи длину запроса."})
        if not 0 < length <= MAX_REQUEST_BYTES:
            return self.json(413, {"error": "Запрос слишком большой. Допустим снимок до 5 МиБ."})
        if not self.app.jobs.acquire(blocking=False):
            return self.json(429, {"error": "Идут два анализа. Повтори запрос через несколько секунд."})
        try:
            try:
                payload = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeError, RecursionError):
                return self.json(400, {"error": "Не удалось прочитать JSON."})
            return self.json(200, self.app.analyze(payload))
        except BadInput as error:
            return self.json(400, {"error": str(error)})
        except OSError:
            return self.json(500, {"error": "Не удалось прочитать файл модели или каталога."})
        finally:
            self.app.jobs.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data" / "artifacts")
    args = parser.parse_args()
    try:
        workspace = Workspace(args.artifacts)
        with ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, app=workspace)) as server:
            print(f"TerraLens is ready: http://127.0.0.1:{server.server_port}  (Ctrl+C to stop)", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"TerraLens: {error}")


if __name__ == "__main__":
    main()
