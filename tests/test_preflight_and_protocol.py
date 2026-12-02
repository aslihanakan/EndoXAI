import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "src"))

import dataset
import preflight
import run_manifest
import train_cv


class TestPreflightAndProtocol(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory(prefix="endoxai_preflight_test_"))
        self.outdir = Path(temporary) / "results"
        self.manifest = json.loads(run_manifest.DEFAULT_MANIFEST.read_text(encoding="utf-8"))

    def test_cpu_rejects_final_training_before_model_or_outputs(self):
        run = self.manifest["runs"][0]
        command = run_manifest.build_train_cmd(run, self.outdir, resume=False)
        with (patch.object(torch.cuda, "is_available", return_value=False),
              patch.object(train_cv, "AuxResNet18") as model,
              patch.object(sys, "argv", command[1:]),
              contextlib.redirect_stderr(io.StringIO()) as err):
            with self.assertRaises(SystemExit) as stopped:
                train_cv.main()
            self.assertEqual(stopped.exception.code, 1)
            self.assertIn("CUDA gerekli", err.getvalue())
            model.assert_not_called()
        with (patch.object(torch.cuda, "is_available", return_value=False),
              patch.object(run_manifest.subprocess, "Popen") as child,
              patch.object(sys, "argv", ["run_manifest", "--results-root", str(self.outdir)]),
              contextlib.redirect_stdout(io.StringIO()),
              contextlib.redirect_stderr(io.StringIO()) as err):
            with self.assertRaises(SystemExit) as stopped:
                run_manifest.main()
            self.assertEqual(stopped.exception.code, 1)
            self.assertIn("CUDA gerekli", err.getvalue())
            child.assert_not_called()
        self.assertFalse(self.outdir.exists())

    def test_local_cpu_smoke_still_runs(self):
        split = dataset.load_split()
        sample = split.groupby("sinif", sort=False).head(2).copy().reset_index(drop=True)
        sample["fold"] = sample.groupby("sinif").cumcount()

        class SmokeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(1, 8)

            def forward(self, x):
                result = self.linear(x)
                return result[:, :3], result[:, 3:]

        def loader(samples, **kwargs):
            labels = torch.tensor(samples.y.to_numpy())
            return [(torch.ones(len(labels), 1), labels, labels)]

        args = ["train_cv", "--variant", "C", "--fast", "--folds", "0", "--outdir", str(self.outdir)]
        with (patch.object(sys, "argv", args), patch.object(train_cv, "device", "cpu"),
              patch.object(train_cv, "load_split", return_value=sample),
              patch.object(train_cv, "run_preflight") as preflight_call,
              patch.object(train_cv, "CropDS", side_effect=lambda frame, *args: frame),
              patch.object(train_cv, "DataLoader", side_effect=loader),
              patch.object(train_cv, "AuxResNet18", side_effect=SmokeModel) as model,
              contextlib.redirect_stdout(io.StringIO()) as output):
            train_cv.main()
            preflight_call.assert_not_called()
            model.assert_called_once()
            self.assertIn("Cihaz: cpu", output.getvalue())
        ckpt = self.outdir / "checkpoints" / "s42" / "fold_0_meta.json"
        env = json.loads(ckpt.read_text(encoding="utf-8"))["env"]
        self.assertEqual(env["device"], "cpu")

    def test_cpu_dry_run_builds_all_cuda_commands_without_launching(self):
        with (patch.object(torch.cuda, "is_available", side_effect=AssertionError("CUDA sorgusu")),
              patch.object(run_manifest.subprocess, "Popen") as child,
              patch.object(sys, "argv", ["run_manifest", "--dry-run", "--results-root", str(self.outdir)]),
              contextlib.redirect_stdout(io.StringIO()) as output):
            run_manifest.main()
        commands = [line for line in output.getvalue().splitlines() if "Komut:" in line]
        self.assertEqual(len(commands), 30)
        for command in commands:
            for options in ("--require-cuda", "--raw-targets", "--lr 0.0001", "--epochs 20 --folds 0 1 2 3 4"):
                self.assertIn(options, command)
        child.assert_not_called()
        self.assertFalse(self.outdir.exists())

    def test_missing_split_and_image_are_rejected(self):
        with patch.object(dataset, "SPLIT_CSV", self.outdir / "missing.csv"):
            with self.assertRaisesRegex(RuntimeError, r"Split CSV.*missing\.csv"):
                preflight.check_dataset()
        with patch.object(dataset, "crop_path", return_value=dataset.CROPS_DIR / "missing.jpg"):
            with self.assertRaisesRegex(RuntimeError, r"Görüntü okunamadı: .*missing\.jpg"):
                preflight.check_dataset()

    def test_unwritable_output_dir_rejected_by_preflight(self):
        with (patch.object(preflight, "training_cuda", return_value="Test GPU"),
              patch.object(preflight, "check_dataset"), patch.object(preflight, "check_targets"),
              patch.object(preflight, "NamedTemporaryFile", side_effect=PermissionError("disk denied"))):
            with self.assertRaisesRegex(RuntimeError, "Çıktı dizini yazılamıyor"):
                preflight.run_preflight([self.outdir])

    def test_invalid_manifest_parameters_are_rejected(self):
        for key, value in (("folds", [0, 1, 2, 3, 99]), ("epochs", 1), ("training_seed", 41),
                           ("control_seed", 44), ("lambda_aux", 0.2), ("perm_id", 1), ("save_models", False),
                           ("outdir", "experiments/runs/A_ref"), ("command", "python broken.py")):
            with self.subTest(key=key):
                modified = copy.deepcopy(self.manifest)
                modified["runs"][0][key] = value
                with self.assertRaises((ValueError, AssertionError, TypeError)):
                    run_manifest.validate_balanced_manifest(modified)
        modified = copy.deepcopy(self.manifest)
        modified["runs"][-1] = modified["runs"][0]
        with self.assertRaisesRegex(ValueError, "30 benzersiz"):
            run_manifest.validate_balanced_manifest(modified)

    def test_fixed_hyperparameter_mismatch_detected(self):
        for key, value in (("backbone", "ResNet50"), ("lr", 0.001), ("optimizer", "Adam (weight_decay=0)"),
                           ("train_batch_size", 64), ("test_batch_size", 8), ("target_scaling", "legacy")):
            with self.subTest(key=key):
                modified = copy.deepcopy(self.manifest)
                modified["fixed_hyperparameters"][key] = value
                with self.assertRaisesRegex(ValueError, rf"fixed_hyperparameters\.{key}"):
                    run_manifest.validate_balanced_manifest(modified)

    def test_valid_manifest_matches_all_30_run_commands(self):
        run_manifest.validate_balanced_manifest(self.manifest)
        runs = self.manifest["runs"]
        self.assertEqual(len({r["exp_id"] for r in runs}), 30)
        self.assertEqual(len({r["outdir"] for r in runs}), 30)
        self.assertEqual(sum(len(r["folds"]) for r in runs), 150)
        self.assertEqual(sum(len(r["folds"]) * r["epochs"] for r in runs), 3000)
        for run in runs:
            cmd = run_manifest.build_train_cmd(run, Path(run["outdir"]), resume=False)
            self.assertEqual(cmd[cmd.index("--lam") + 1], "0.0" if run["variant"] == "A" else "0.1")
            self.assertEqual("--save-models" in cmd, run["group"] in ("A_gpu", "C"))


if __name__ == "__main__":
    unittest.main()
