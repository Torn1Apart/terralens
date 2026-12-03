import base64
import json
import threading
import unittest
from functools import partial
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from server import Handler, ROOT, Workspace


class TerraLensHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = Workspace(ROOT / "data" / "artifacts")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, app=app))
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.origin = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join()
        cls.server.server_close()

    def read(self, path):
        with urlopen(self.origin + path, timeout=20) as response:
            return response.read()

    def analyze(self, payload):
        request = Request(self.origin + "/api/analyze", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=20) as response:
            return json.load(response)

    def test_gallery_analysis_and_stress_condition(self):
        overview = json.loads(self.read("/api/overview"))
        examples = json.loads(self.read("/api/examples"))["examples"]
        star = examples[0]
        clear = self.analyze({"example_id": star["id"]})
        haze = self.analyze({"example_id": star["id"], "condition": "haze"})
        self.assertEqual(clear["label"], star["label"])
        self.assertEqual(clear["predictions"][0]["label"], star["predicted"])
        self.assertEqual(haze["condition"], "haze")
        self.assertNotEqual(clear["image_url"], haze["image_url"])
        probabilities = [item["probability"] for item in clear["predictions"]]
        self.assertEqual(len(probabilities), len(overview["classes"]))
        self.assertAlmostEqual(sum(probabilities), 1.0, places=5)
        self.assertTrue(all(-1 <= cell <= 1 for row in clear["heatmap"] for cell in row))
        neighbor = clear["neighbors"][0]
        self.assertTrue(neighbor["id"].startswith("ref-"))
        self.assertTrue(self.read(f"/api/images/{neighbor['id']}.jpg").startswith(b"\xff\xd8"))

    def test_uploaded_image_has_no_dataset_label(self):
        sample = json.loads(self.read("/api/examples"))["examples"][0]
        image = self.read(f"/api/images/{sample['id']}.jpg")
        response = self.analyze({"image": base64.b64encode(image).decode("ascii")})
        self.assertNotIn("example_id", response)
        self.assertNotIn("label", response)
        self.assertEqual(response["predictions"][0]["label"], sample["predicted"])

    def test_invalid_image_and_condition_are_reported(self):
        for body in ({"image": "%%%?"}, {"image": "dGVzdA=="}, {"example_id": "unknown"},
                     {"image": "AA==", "condition": []}, {"example_id": "a", "image": "AA=="}):
            with self.subTest(body=body), self.assertRaises(HTTPError) as problem:
                self.analyze(body)
            self.assertEqual(problem.exception.code, 400)
            with problem.exception as response:
                self.assertTrue(json.load(response)["error"])
