import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "src"))

import evaluate
import run_manifest
from fixture_oof import synthetic_oof, synthetic_provenance
from provenance import provenance_digest, sha256_file
from train_cv import atomic_write_csv, run_signature, run_tag, verify_run_config


class TestBalancedDelivery(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="endoxai_delivery_")))

    def test_all_runs_validate_and_produce_separate_scientific_outputs(self):
        manifest_path = run_manifest.DEFAULT_MANIFEST
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        results = self.folder / "runs"
        for run in manifest["runs"]:
            seed = run["training_seed"]
            sig = run_signature(run["variant"], seed, run["control_seed"], run["perm_id"], run["lambda_aux"],
                                run["epochs"], 0.0001, False, run["save_models"])
            provenance = synthetic_provenance(sig)
            sig["provenance_sha256"] = provenance_digest(provenance)
            _, tag = run_tag(sig)
            folder = run_manifest.resolve_outdir(run, str(results))
            checkpoint = folder / "checkpoints" / f"s{seed}"
            checkpoint.mkdir(parents=True)
            (checkpoint / "run_config.json").write_text(json.dumps({"exp_id": run["exp_id"],
                "provenance": provenance, **sig}), encoding="utf-8")
            df = synthetic_oof(seed + (run["control_seed"] or 0))
            final = folder / f"kirpma_tahminleri_{tag}_s{seed}.csv"
            atomic_write_csv(df, final)
            for fold in run["folds"]:
                oof = checkpoint / f"fold_{fold}_oof.csv"
                atomic_write_csv(df[df.fold == fold], oof)
                weights = folder / f"cv_kirpma_{tag}_s{seed}_fold{fold}.pt"
                model_hash = None
                if run["save_models"]:
                    weights.write_bytes(b"synthetic weight fixture")
                    model_hash = sha256_file(weights)
                (checkpoint / f"fold_{fold}_meta.json").write_text(json.dumps({"exp_id": run["exp_id"],
                    "fold": fold, "completed": True, "signature": sig, "oof_csv_sha256": sha256_file(oof),
                    "model_pt_sha256": model_hash}), encoding="utf-8")

        verified = evaluate.load_balanced_results(manifest_path, str(results))
        self.assertEqual(len(verified), 30)
        report = self.folder / "analysis"
        evaluate.balanced_report(verified, report, boot=5, manifest_path=manifest_path)
        primary = pd.read_csv(report / "run_metrics.csv")
        self.assertEqual(len(primary), 30)
        self.assertTrue({"macro_auroc", "die_ap", "macro_f1", "balanced_accuracy", "ap_ovar"}.issubset(primary))
        summary = pd.read_csv(report / "summary.csv")
        control = summary[(summary.group == "D_random_membership") & (summary.metric == "die_ap")]
        self.assertEqual(set(control.axis), {"training_seed", "control_seed"})
        self.assertEqual(len(pd.read_csv(report / "ensemble_metrics.csv")), 6)
        payload = json.loads((report / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((payload["total_folds"], payload["reference"]), (150, "A_gpu"))
        self.assertIn("0.374", payload["random_membership_limitation"])
        self.assertEqual({row["comparison"] for row in payload["comparisons"]}, {f"C - {n}" for n in evaluate.COMPARISONS})
        self.assertEqual(len(pd.read_csv(report / "paired_bootstrap.csv")), 10)

        duplicate = final.with_name("kirpma_tahminleri_duplicate_s44.csv")
        shutil.copyfile(final, duplicate)
        with self.assertRaisesRegex(ValueError, "29/30.*Eksik/geçersiz"):
            evaluate.load_balanced_results(manifest_path, str(results))
        duplicate.unlink()
        oof.unlink()
        with self.assertRaisesRegex(ValueError, "29/30.*Eksik/geçersiz"):
            evaluate.load_balanced_results(manifest_path, str(results))

    def test_changed_resume_source_or_environment_is_rejected(self):
        saved = {"env": {"gpu": "T4", "cuda": "12.6"}, "images_sha256": "images-a"}
        sig = {"provenance_sha256": provenance_digest(saved)}
        path = self.folder / "run_config.json"
        path.write_text(json.dumps({"exp_id": "x", "provenance": saved, **sig}), encoding="utf-8")
        verify_run_config(path, sig, "x", provenance=saved)
        for key, value in (("env", {"gpu": "L4", "cuda": "12.6"}), ("images_sha256", "images-b")):
            with self.subTest(changed=key):
                with self.assertRaisesRegex(ValueError, key):
                    verify_run_config(path, sig, "x", provenance={**saved, key: value})

    def test_runner_preserves_existing_log(self):
        out = self.folder / "out"
        manifest = self.folder / "local.json"
        manifest.write_text(json.dumps({"runs": [{"exp_id": "LOCAL", "variant": "C", "lambda_aux": 0.1,
            "training_seed": 42, "epochs": 1, "folds": [0], "outdir": str(out),
            "command": f'python experiments/src/train_cv.py --variant C --seeds 42 --lam 0.1 --outdir "{out}"'}]}),
            encoding="utf-8")
        log = self.folder / "LOCAL.log"
        log.write_text("old log", encoding="utf-8")
        child = Mock(stdout=io.StringIO("new log\n"), returncode=0)
        with (patch.object(sys, "argv", ["run_manifest", "--manifest", str(manifest), "--log-dir", str(self.folder)]),
              patch.object(run_manifest.subprocess, "Popen", return_value=child),
              contextlib.redirect_stdout(io.StringIO())):
            run_manifest.main()
        self.assertEqual(log.read_text(encoding="utf-8"), "old log")
        self.assertEqual(next(self.folder.glob("LOCAL.*.log")).read_text(encoding="utf-8"), "new log\n")
