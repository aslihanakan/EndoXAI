"""HTTP integration tests against a local Uvicorn worker and frozen checkpoints."""

import base64
import csv
import http.client
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["peritoneum", "ovar", "tie"]
FIELDS = {"x": 32, "y": 32, "w": 120, "h": 120, "fold": 0}


class TestBackendHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            cls.port = listener.getsockname()[1]
        log = tempfile.TemporaryFile()
        cls.addClassCleanup(log.close)
        process = subprocess.Popen(
            [sys.executable, "-B", "-m", "uvicorn", "backend.api:app", "--host", "127.0.0.1", "--port", str(cls.port)],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                 "CORS_ORIGINS": "http://localhost:3000, http://localhost:5173"},
        )

        def cleanup():
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)

        cls.addClassCleanup(cleanup)
        deadline = time.monotonic() + 45
        while process.poll() is None and time.monotonic() < deadline:
            try:
                if cls.request("GET", "/health", timeout=1)[0] == 200:
                    break
            except OSError:
                time.sleep(0.15)
        else:
            log.seek(0)
            raise RuntimeError(f"Backend HTTP fixture failed to start: {log.read().decode(errors='replace')}")

        image = Image.new("RGB", (220, 220), (160, 100, 82))
        painter = ImageDraw.Draw(image)
        painter.ellipse((44, 34, 153, 112), fill=(81, 44, 26))
        painter.rectangle((35, 126, 180, 153), fill=(220, 147, 117))
        with io.BytesIO() as output:
            image.save(output, format="PNG")
            cls.image = output.getvalue()

    @classmethod
    def request(cls, method, path, *, body=None, headers=None, timeout=120):
        client = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=timeout)
        try:
            client.request(method, path, body=body, headers=headers or {})
            response = client.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            client.close()

    def json_request(self, method, path):
        status, _, payload = self.request(method, path)
        return status, json.loads(payload)

    def predict(self, fields, image=None, include_file=True):
        boundary = b"endoxai-test-form-boundary"
        parts = [b"--" + boundary + f'\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
                 for key, value in fields.items()]
        if include_file:
            parts.append(b"--" + boundary + b'\r\nContent-Disposition: form-data; name="image"; filename="sample.png"'
                         b"\r\nContent-Type: image/png\r\n\r\n" + (self.image if image is None else image) + b"\r\n")
        body = b"".join(parts) + b"--" + boundary + b"--\r\n"
        status, _, payload = self.request("POST", "/predict", body=body,
                                          headers={"Content-Type": f"multipart/form-data; boundary={boundary.decode()}"})
        return status, json.loads(payload)

    def verify_heatmap(self, result, size):
        heatmap = result["heatmap"]
        self.assertEqual(result["method"], "Grad-CAM")
        self.assertEqual((heatmap["width"], heatmap["height"]), size)
        with Image.open(io.BytesIO(base64.b64decode(heatmap["data"], validate=True))) as decoded:
            self.assertEqual((decoded.format, decoded.mode, decoded.size), ("PNG", "L", size))
            decoded.load()

    def test_health_config_swagger_and_cors(self):
        status, health = self.json_request("GET", "/health")
        self.assertEqual((status, health["status"]), (200, "ok"))
        status, conf = self.json_request("GET", "/config")
        self.assertEqual(status, 200)
        self.assertEqual([item["id"] for item in conf["classes"]], CLASSES)
        self.assertEqual(conf["threshold_scope"], "legacy_only")
        status, _, html = self.request("GET", "/docs")
        self.assertEqual(status, 200)
        self.assertIn(b"Swagger UI", html)
        status, schema = self.json_request("GET", "/openapi.json")
        self.assertEqual(status, 200)
        self.assertEqual(set(schema["paths"]), {"/health", "/config", "/predict", "/api/gene/pathways", "/api/research/results"})
        for origin, expected in (("http://localhost:5173", 200), ("https://unlisted.example", 400)):
            status, headers, _ = self.request("OPTIONS", "/predict", headers={"Origin": origin,
                                               "Access-Control-Request-Method": "POST"})
            self.assertEqual(status, expected)
            self.assertEqual(headers.get("access-control-allow-origin"), origin if expected == 200 else None)

    def test_pathways_reads_exact_source_values(self):
        source = json.loads((ROOT / "data/pathway/cnn_pathway_targets.json").read_text(encoding="utf-8"))
        for idx, lesion in enumerate(("peritoneum", "ovarian", "DIE")):
            status, response = self.json_request("GET", f"/api/gene/pathways?lesion_type={lesion}")
            self.assertEqual((status, response["type"]), (200, "class_level_reference_profile"))
            self.assertEqual([item["id"] for item in response["values"]], source["pathway_order"])
            self.assertEqual([item["value"] for item in response["values"]], source["targets"][idx])
        self.assertEqual(self.json_request("GET", "/api/gene/pathways?lesion_type=unknown")[0], 422)
        self.assertEqual(self.json_request("GET", "/api/gene/pathways")[0], 422)

    def test_research_results_source_contract(self):
        status, response = self.json_request("GET", "/api/research/results")
        self.assertEqual(status, 200)
        self.assertEqual(response["experiment_summary"]["reference"], "A_gpu")
        self.assertEqual([response["experiment_summary"][k] for k in ("runs", "folds", "fold_epochs")], [30, 150, 3000])
        self.assertEqual(len(response["model_comparison"]), 6)
        self.assertEqual(len(response["die_metrics"]), 6)
        self.assertEqual(len(response["bootstrap"]["comparisons"]), 10)
        self.assertFalse(response["bootstrap"]["multiplicity_adjusted"])
        self.assertGreaterEqual(len(response["scientific_limitations"]), 4)
        self.assertEqual(self.request("POST", "/api/research/results")[0], 405)

    def test_dashboard_seed_and_ensemble_values_match_sources(self):
        status, payload = self.json_request("GET", "/api/research/results")
        self.assertEqual(status, 200)
        root = ROOT / "experiments/runs/balanced_v1/analysis"
        with (root / "seed_metrics.csv").open(encoding="utf-8", newline="") as file:
            expected = {(r["group"], r["axis"], int(r["seed"])): (float(r["macro_auroc"]), float(r["die_ap"]))
                        for r in csv.DictReader(file)}
        self.assertEqual({(r["model"], r["axis"], r["seed"]): (r["macro_auroc"], r["die_ap"])
                          for r in payload["seed_metrics"]}, expected)
        with (root / "ensemble_metrics.csv").open(encoding="utf-8", newline="") as file:
            rows = {r["group"]: r for r in csv.DictReader(file)}
        self.assertEqual(len(payload["ensemble_results"]), 6)
        for result in payload["ensemble_results"]:
            original = rows[result["model"]]
            self.assertEqual(result["n_runs"], int(original["n_runs"]))
            for field in ("macro_auroc", "macro_f1", "balanced_accuracy", "die_ap"):
                self.assertEqual(result["metrics"][field], float(original[field]))
            self.assertAlmostEqual(result["metrics"]["macro_ap"], sum(float(original[f"ap_{c}"]) for c in CLASSES) / 3)

    def test_frontend_and_allowlisted_figure_assets(self):
        status, headers, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("content-security-policy"))
        self.assertIn(b"Research overview", html)
        self.assertEqual(self.request("GET", "/ui/assets/app.mjs")[0], 200)
        for name in ("endoxai-mark.svg", "biomedical-hero.svg", "biomedical-icons.svg"):
            with self.subTest(asset=name):
                status, headers, svg = self.request("GET", f"/ui/assets/{name}")
                self.assertEqual(status, 200)
                self.assertEqual(headers.get("content-type"), "image/svg+xml")
                self.assertIn(b"<svg", svg)
        original = ROOT / "experiments/results/balanced_v1_extended/roc_seed_mean.png"
        status, _, figure = self.request("GET", "/research-figures/roc_seed_mean.png")
        self.assertEqual(status, 200)
        self.assertEqual(hashlib.sha256(figure).digest(), hashlib.sha256(original.read_bytes()).digest())
        for path in ("/data/crops/kirpma_split_v1.csv", "/backend/models/cv_fold0.pt",
                     "/research-figures/run_metrics_exploratory.csv", "/research-figures/../data/pathway/cnn_pathway_targets.json",
                     "/ui/assets/README.md"):
            with self.subTest(path=path):
                self.assertEqual(self.request("GET", path)[0], 404)

    def test_invalid_requests(self):
        scenarios = [({"model": "unknown"}, None, True, 422, "INVALID_MODEL"),
                     ({"model": "C"}, None, True, 422, "BOX_REQUIRED"),
                     ({"model": "C", "mode": "full"}, None, True, 422, "MODEL_REQUIRES_CROP"),
                     ({"model": "C", **FIELDS, "fold": 5}, None, True, 422, "INVALID_FOLD"),
                     ({"model": "C", **FIELDS, "w": "nan"}, None, True, 422, "INVALID_BOX"),
                     ({"model": "C", **FIELDS, "x": 300}, None, True, 422, "BOX_OUTSIDE_IMAGE"),
                     ({"model": "C", **FIELDS, "target_class": "invalid"}, None, True, 422, "INVALID_TARGET"),
                     ({"model": "C", **FIELDS}, b"invalid image", True, 400, "IMAGE_UNREADABLE"),
                     ({"model": "C", **FIELDS}, None, False, 422, "VALIDATION_ERROR")]
        for fields, data, include, expected, code in scenarios:
            with self.subTest(code=code):
                status, response = self.predict(fields, data, include_file=include)
                self.assertEqual((status, response["error"]["code"]), (expected, code))

    def test_legacy_full_image_remains_available(self):
        status, result = self.predict({"mode": "full", "fold": 0})
        self.assertEqual(status, 200, result)
        self.assertEqual(result["model_version"]["legacy_release"], "0.2.0")
        self.assertEqual(result["explanation"]["target"], "evidence_logit")
        self.verify_heatmap(result["explanation"], (384, 224))

    def test_opt_in_exif_coordinates_match_upright_preview(self):
        rotated = Image.new("RGB", (120, 80), (82, 120, 154))
        exif = rotated.getexif()
        exif[274] = 6
        with io.BytesIO() as buffer:
            rotated.save(buffer, format="JPEG", exif=exif)
            data = buffer.getvalue()
        status, legacy = self.predict({"mode": "full", "fold": 0}, data)
        self.assertEqual(status, 200)
        self.assertEqual(legacy["input"]["original_size"], [120, 80])
        fields = {"model": "A_gpu", "fold": 0, "x": 20, "y": 86, "w": 30, "h": 30}
        status, upright = self.predict({**fields, "apply_exif_orientation": "true"}, data)
        self.assertEqual(status, 200, upright.get("error"))
        self.assertEqual(upright["input"]["original_size"], [80, 120])
        self.assertEqual(self.predict(fields, data)[0], 422)

    def test_matched_fold_comparison_and_single_inference(self):
        status, result = self.predict({**FIELDS, "model": "compare", "target_class": "tie", "overlay": "true"})
        self.assertEqual(status, 200, result.get("error"))
        self.assertEqual(result["gradcam_target_class"], "tie")
        self.assertEqual(set(result["predictions"]), {"A_gpu", "C"})
        for variant, item in result["predictions"].items():
            self.assertEqual(item["model"]["training_seeds"], [42, 43, 44])
            self.assertEqual((item["model"]["folds"], item["model"]["n_models"]), ([0], 3))
            pred = item["prediction"]
            self.assertEqual(list(pred["softmax_scores"]), CLASSES)
            self.assertAlmostEqual(sum(pred["softmax_scores"].values()), 1, places=6)
            self.assertEqual(pred["predicted_class"], max(pred["softmax_scores"], key=pred["softmax_scores"].get))
            self.assertNotIn("low_confidence", pred)
            self.assertEqual(item["explanation"]["target"], "tie")
            self.assertTrue(item["explanation"]["overlay_png_base64"])
            self.verify_heatmap(item["explanation"], (224, 224))
            self.assertEqual(item["pathway"]["class_reference"]["type"], "class_level_reference_profile")
            aux = item["pathway"]["auxiliary_prediction"]
            if variant == "A_gpu":
                self.assertIsNone(aux)
            else:
                self.assertEqual((aux["type"], len(aux["values"])), ("image_model_auxiliary_output", 5))
            status, single = self.predict({**FIELDS, "model": variant, "target_class": "tie"})
            self.assertEqual(status, 200, single.get("error"))
            self.assertEqual(single["predictions"][variant]["prediction"], pred)
            self.assertEqual(single["predictions"][variant]["explanation"]["heatmap"], item["explanation"]["heatmap"])

    def test_default_all_fold_ensemble_and_shared_target(self):
        status, result = self.predict({k: v for k, v in dict(FIELDS, model="compare").items() if k != "fold"})
        self.assertEqual(status, 200, result.get("error"))
        self.assertEqual(result["input"]["models_used"], 30)
        target = result["predictions"]["A_gpu"]["prediction"]["predicted_class"]
        self.assertEqual(result["gradcam_target_class"], target)
        for item in result["predictions"].values():
            self.assertEqual((item["model"]["folds"], item["model"]["n_models"]), ([0, 1, 2, 3, 4], 15))
            self.assertEqual(item["explanation"]["target"], target)
            self.verify_heatmap(item["explanation"], (224, 224))

    def test_held_out_crop_matches_saved_oof_scores(self):
        split = ROOT / "data/crops/kirpma_split_v1.csv"
        with split.open(encoding="utf-8-sig", newline="") as stream:
            eligible = sorted((row for row in csv.DictReader(stream) if row["fold"] == "0"
                               and row["cok_etiketli"].lower() != "true"), key=lambda row: row["yol"])
        for row in eligible:
            with Image.open(split.parent / row["yol"].replace("\\", "/")) as crop:
                side = crop.width
                if side != crop.height or side % 10 or side < 30:
                    continue
                pad = 20
                canvas = Image.new("RGB", (side + 2 * pad, side + 2 * pad))
                canvas.paste(crop.convert("RGB"), (pad, pad))
                with io.BytesIO() as buffer:
                    canvas.save(buffer, format="PNG")
                    payload = buffer.getvalue()
                inset = side // 10
                break
        else:
            self.fail("No eligible square held-out crop was found")

        status, result = self.predict({"model": "compare", "fold": 0, "x": pad + inset,
                                       "y": pad + inset, "w": side - 2 * inset, "h": side - 2 * inset}, payload)
        self.assertEqual(status, 200, result.get("error"))
        self.assertEqual(result["input"]["crop_box"], [pad, pad, pad + side, pad + side])
        for group, dirname in (("A_gpu", "A_gpu"), ("C", "C_lam0.1")):
            actual = result["predictions"][group]["prediction"]["softmax_scores"]
            per_seed = []
            for seed in (42, 43, 44):
                folder = ROOT / "experiments/runs/balanced_v1" / dirname / f"s{seed}"
                file, = folder.glob(f"kirpma_tahminleri_*_s{seed}.csv")
                with file.open(encoding="utf-8", newline="") as stream:
                    per_seed.append(next(entry for entry in csv.DictReader(stream) if entry["yol"] == row["yol"]))
            for key in CLASSES:
                self.assertAlmostEqual(actual[key], sum(float(entry[f"p_{key}"]) for entry in per_seed) / 3, delta=5e-5)


if __name__ == "__main__":
    unittest.main()
