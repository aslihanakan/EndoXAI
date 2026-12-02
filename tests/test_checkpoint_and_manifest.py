"""EndoXAI ADIM 4 Birim Testleri: Checkpoint, Resume, Manifest Otomasyonu ve CSV Doğrulaması.
"""
import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "src"))

import train_cv
from train_cv import (
    atomic_write_csv,
    atomic_write_text,
    run_signature,
    run_tag,
    sha256_file,
    validate_final_oof_df,
    verify_fold_checkpoint,
)
from run_manifest import build_train_cmd, check_run_status, resolve_outdir, validate_run_consistency
from fixture_oof import synthetic_oof, synthetic_provenance
from provenance import provenance_digest

MANIFEST_PATH = ROOT / "experiments" / "configs" / "experiment_manifest.json"


class TestCheckpointAndManifest(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="endoxai_test_"))

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def write_completed_run(self, run, outdir):
        sig = run_signature(run["variant"], run["training_seed"], run["control_seed"], run["perm_id"],
                            run["lambda_aux"], run["epochs"], 1e-4, False, run["save_models"])
        _, tag = run_tag(sig)
        seed = run["training_seed"]
        ckpt = outdir / "checkpoints" / f"s{seed}"
        ckpt.mkdir(parents=True)
        provenance = synthetic_provenance(sig)
        sig["provenance_sha256"] = provenance_digest(provenance)
        atomic_write_text(ckpt / "run_config.json", json.dumps(dict(sig, exp_id=run["exp_id"], provenance=provenance)))
        reference = synthetic_oof()
        for k in run["folds"]:
            oof_path = ckpt / f"fold_{k}_oof.csv"
            atomic_write_csv(reference[reference.fold == k], oof_path)
            model_hash = None
            if run["save_models"]:
                model_path = outdir / f"cv_kirpma_{tag}_s{seed}_fold{k}.pt"
                model_path.write_bytes(b"fixture weights")
                model_hash = sha256_file(model_path)
            atomic_write_text(ckpt / f"fold_{k}_meta.json", json.dumps({
                "exp_id": run["exp_id"], "fold": k, "completed": True, "signature": sig,
                "oof_csv_sha256": sha256_file(oof_path), "model_pt_sha256": model_hash,
            }))
        final = outdir / f"kirpma_tahminleri_{tag}_s{seed}.csv"
        atomic_write_csv(reference, final)
        return ckpt, final, tag

    def test_manifest_30_unique_ids_and_outdirs(self):
        """30 benzersiz deney kimliği ve çıktı dizini doğrulaması."""
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["total_runs"], 30)
        self.assertEqual(manifest["total_folds"], 150)
        self.assertEqual(manifest["total_epochs"], 3000)
        runs = manifest["runs"]
        self.assertEqual(len(runs), 30)

        exp_ids = [r["exp_id"] for r in runs]
        outdirs = [r["outdir"] for r in runs]
        self.assertEqual(len(set(exp_ids)), 30, "Yinelenen exp_id var!")
        self.assertEqual(len(set(outdirs)), 30, "Yinelenen outdir var!")

        for r in runs:
            validate_run_consistency(r)

    def test_seed_isolation_in_outdir(self):
        """Farklı training seed kayıtlarının ayrı klasörlerde tutulması."""
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        c_runs = [r for r in manifest["runs"] if r["group"] == "C"]
        self.assertEqual(len(c_runs), 3)
        dirs = {r["training_seed"]: r["outdir"] for r in c_runs}
        self.assertNotEqual(dirs[42], dirs[43])
        self.assertNotEqual(dirs[43], dirs[44])
        self.assertTrue(dirs[42].endswith("s42"))
        self.assertTrue(dirs[43].endswith("s43"))

    def test_fold_checkpoint_verify_and_corruption_detection(self):
        """Fold tamamlanma kaydı, bozuk checkpoint, checksum ve eksik .pt ağırlığı tespiti."""
        ckpt_dir = self.tmp_dir / "checkpoints" / "s42"
        ckpt_dir.mkdir(parents=True)

        # Sahte geçerli OOF CSV
        oof_df = pd.DataFrame({
            "yol": ["a.jpg", "b.jpg"],
            "goruntu": ["frame-a.jpg", "frame-b.jpg"],
            "ann_id": [11, 12],
            "case_id": [101, 102],
            "group": ["case_101", "case_102"],
            "fold": [0, 0],
            "sinif": ["peritoneum", "ovar"],
            "y": [0, 1],
            "p_peritoneum": [0.8, 0.2],
            "p_ovar": [0.1, 0.7],
            "p_tie": [0.1, 0.1],
        })
        oof_path = ckpt_dir / "fold_0_oof.csv"
        atomic_write_csv(oof_df, oof_path)
        oof_hash = sha256_file(oof_path)

        # Sahte .pt dosyası
        pt_path = self.tmp_dir / "cv_kirpma_test_s42_fold0.pt"
        pt_path.write_bytes(b"dummy_weights_123")
        pt_hash = sha256_file(pt_path)

        run_sig = {
            "variant": "C",
            "training_seed": 42,
            "control_seed": None,
            "perm_id": None,
            "lambda_aux": 0.1,
            "epochs": 20,
            "lr": 1e-4,
            "batch_size": 16,
            "test_batch_size": 32,
            "legacy_scale": False,
            "save_models": True,
            "split_csv_sha256": "abc",
            "targets_json_sha256": "def",
            "data_version": "GLENDA_v1.5_clean560",
        }
        meta = {
            "fold": 0,
            "completed": True,
            "signature": run_sig,
            "oof_csv_sha256": oof_hash,
            "model_pt_sha256": pt_hash,
        }
        meta_path = ckpt_dir / "fold_0_meta.json"
        atomic_write_text(meta_path, json.dumps(meta))

        # 1. Geçerli checkpoint
        ok, _, reason = verify_fold_checkpoint(ckpt_dir, self.tmp_dir, 0, "test", 42, run_sig, oof_df)
        self.assertTrue(ok, f"Geçerli checkpoint reddedildi: {reason}")

        # 2. Uyumsuz lambda reddi
        bad_lam_sig = dict(run_sig, lambda_aux=1.0)
        with self.assertRaises(ValueError):
            verify_fold_checkpoint(ckpt_dir, self.tmp_dir, 0, "test", 42, bad_lam_sig, oof_df)

        # 3. Uyumsuz control_seed reddi
        bad_cs_sig = dict(run_sig, control_seed=22)
        with self.assertRaises(ValueError):
            verify_fold_checkpoint(ckpt_dir, self.tmp_dir, 0, "test", 42, bad_cs_sig, oof_df)

        # 4. Eksik model ağırlığı (.pt) tespiti
        pt_path.unlink()
        ok, _, reason = verify_fold_checkpoint(ckpt_dir, self.tmp_dir, 0, "test", 42, run_sig, oof_df)
        self.assertFalse(ok)
        self.assertIn("eksik model ağırlığı", reason)

        # 5. Bozuk OOF CSV (checksum uyuşmazlığı)
        pt_path.write_bytes(b"dummy_weights_123")
        oof_path.write_text("corrupted", encoding="utf-8")
        ok, _, reason = verify_fold_checkpoint(ckpt_dir, self.tmp_dir, 0, "test", 42, run_sig, oof_df)
        self.assertFalse(ok)
        self.assertIn("checksum", reason)

        # 6. Bozuk meta JSON
        meta_path.write_text("{not_valid_json", encoding="utf-8")
        ok, _, reason = verify_fold_checkpoint(ckpt_dir, self.tmp_dir, 0, "test", 42, run_sig, oof_df)
        self.assertFalse(ok)
        self.assertIn("bozuk meta JSON", reason)

    def test_final_csv_validation(self):
        """Nihai OOF CSV bütünlük doğrulaması (560 satır, NaN/Inf/olasılık toplamı)."""
        df = synthetic_oof()
        validate_final_oof_df(df, expected_rows=560)

        # NaN eklendiğinde reddetmeli
        df_nan = df.copy()
        df_nan.loc[0, "p_peritoneum"] = np.nan
        with self.assertRaises(AssertionError):
            validate_final_oof_df(df_nan, expected_rows=560)

        # Olasılık toplamı bozulduğunda reddetmeli
        df_sum = df.copy()
        df_sum.loc[0, "p_peritoneum"] = 0.99
        with self.assertRaises(AssertionError):
            validate_final_oof_df(df_sum, expected_rows=560)

    def test_run_manifest_filtering_dry_run_and_skip(self):
        """Manifest filtreleme, dry-run ve tamamlanmış deneyin atlanması."""
        # Dry-run seed 42 (10 koşu olmalı)
        res = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "experiments" / "src" / "run_manifest.py"),
             "--seeds", "42", "--dry-run"],
            capture_output=True, encoding="utf-8", check=True
        )
        self.assertIn("Seçilen Koşu: 10/30", res.stdout)
        self.assertIn("[DRY-RUN", res.stdout)

        # Tamamlanmış koşuyu kontrol etme (sahte tamamlanmış dizin)
        fake_root = self.tmp_dir / "balanced_v1"
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        run_c = next(run for run in manifest["runs"] if run["exp_id"] == "EXP_04_C_s42")
        eff_out = resolve_outdir(run_c, str(fake_root))
        self.assertEqual(check_run_status(run_c, eff_out), "BEKLIYOR")
        self.write_completed_run(run_c, eff_out)
        self.assertEqual(check_run_status(run_c, eff_out), "TAMAMLANDI")
        res = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "experiments" / "src" / "run_manifest.py"),
             "--exp-ids", run_c["exp_id"], "--resume", "--results-root", str(fake_root)],
            capture_output=True, encoding="utf-8", check=True
        )
        self.assertIn("[ATLANDI - TAMAMLANDI]", res.stdout)
        self.assertFalse((fake_root / "logs" / f"{run_c['exp_id']}.log").exists())

    def test_automation_stops_on_failure(self):
        """Başarısız koşuda otomasyonun sonraki koşuya geçmeden durması (fail-fast)."""
        bad_outdir = str(self.tmp_dir / "ilk koşu" / "bad1")
        next_outdir = str(self.tmp_dir / "ikinci koşu" / "bad2")
        bad_manifest = {
            "runs": [
                {
                    "exp_id": "BAD_01",
                    "group": "C",
                    "variant": "C",
                    "training_seed": 42,
                    "control_seed": None,
                    "perm_id": None,
                    "lambda_aux": 0.1,
                    "epochs": 1,
                    "folds": [99],  # Geçersiz fold -> train_cv hata verecek
                    "save_models": False,
                    "outdir": bad_outdir,
                    "command": f'python experiments/src/train_cv.py --variant C --lam 0.1 --seeds 42 --outdir "{bad_outdir}"'
                },
                {
                    "exp_id": "SHOULD_NOT_RUN_02",
                    "group": "C",
                    "variant": "C",
                    "training_seed": 43,
                    "control_seed": None,
                    "perm_id": None,
                    "lambda_aux": 0.1,
                    "epochs": 1,
                    "folds": [98],  # Fail-fast bozulsa bile test eğitim başlatmaz.
                    "save_models": False,
                    "outdir": next_outdir,
                    "command": f'python experiments/src/train_cv.py --variant C --lam 0.1 --seeds 43 --outdir "{next_outdir}"'
                }
            ]
        }
        m_path = self.tmp_dir / "bad_manifest.json"
        m_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
        for path in (r"C:\Data\ilk koşu\bad1", "/content/Drive alanı/bad1"):
            with self.subTest(path=path):
                run = dict(bad_manifest["runs"][0], outdir=path)
                run["command"] = run["command"].replace(bad_outdir, path)
                validate_run_consistency(run)
        windows_path = r"C:\Data\bad1"
        run = dict(bad_manifest["runs"][0], outdir=windows_path)
        run["command"] = run["command"].replace(f'"{bad_outdir}"', windows_path)
        validate_run_consistency(run)

        log_dir = self.tmp_dir / "log files"
        res = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / "experiments" / "src" / "run_manifest.py"),
             "--manifest", str(m_path), "--log-dir", str(log_dir)],
            capture_output=True, encoding="utf-8"
        )
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertRegex(res.stdout, r"--folds: .*\b99\b")
        self.assertIn("Fail-fast kuralı gereği sonraki koşuya geçilmedi", res.stdout)
        self.assertNotIn("SHOULD_NOT_RUN_02", res.stdout)
        self.assertFalse(Path(bad_outdir).exists())
        self.assertFalse(Path(next_outdir).exists())
        self.assertEqual([p.name for p in log_dir.iterdir()], ["BAD_01.log"])

    def test_final_csv_cannot_hide_bad_fold_checkpoint(self):
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        run = next(run for run in manifest["runs"] if run["exp_id"] == "EXP_04_C_s42")
        ckpt, final, tag = self.write_completed_run(run, self.tmp_dir)
        oof = ckpt / "fold_2_oof.csv"
        meta = ckpt / "fold_2_meta.json"
        config = ckpt / "run_config.json"
        weights = self.tmp_dir / f"cv_kirpma_{tag}_s42_fold2.pt"
        original = {p: p.read_bytes() for p in (oof, meta, weights, final, config)}
        self.assertEqual(check_run_status(run, self.tmp_dir), "TAMAMLANDI")

        for artifact in (oof, meta, weights):
            with self.subTest(missing=artifact.name):
                artifact.unlink()
                self.assertTrue(final.is_file())
                self.assertEqual(check_run_status(run, self.tmp_dir), "YARIM")
                artifact.write_bytes(original[artifact])

        for artifact in (oof, meta, weights, final, config):
            with self.subTest(corrupt=artifact.name):
                artifact.write_bytes(b"corrupted")
                self.assertEqual(check_run_status(run, self.tmp_dir), "YARIM")
                artifact.write_bytes(original[artifact])

        oof.write_bytes(b"unrecognized,column\n1,2\n")
        atomic_write_text(meta, json.dumps(dict(json.loads(original[meta]), oof_csv_sha256=sha256_file(oof))))
        self.assertEqual(check_run_status(run, self.tmp_dir), "YARIM")

        for col, value in (("yol", "other.jpg"), ("case_id", 0), ("group", "other"), ("fold", 4),
                           ("y", 2), ("p_ovar", 1.2), ("p_tie", np.inf)):
            with self.subTest(checksummed_but_invalid=col):
                df = pd.read_csv(io.BytesIO(original[oof]))
                df.loc[0, col] = value
                atomic_write_csv(df, oof)
                data = dict(json.loads(original[meta]), oof_csv_sha256=sha256_file(oof))
                atomic_write_text(meta, json.dumps(data))
                self.assertEqual(check_run_status(run, self.tmp_dir), "YARIM")
        oof.write_bytes(original[oof])

        recorded = json.loads(original[meta])
        for field, value in (("fold", 3), ("exp_id", "other"), ("signature", {**recorded["signature"], "epochs": 1})):
            with self.subTest(invalid_metadata=field):
                atomic_write_text(meta, json.dumps({**recorded, field: value}))
                self.assertEqual(check_run_status(run, self.tmp_dir), "YARIM")
        meta.write_bytes(original[meta])

        df = pd.read_csv(final)
        df.loc[0, train_cv.PROB_COLS] = [0.0, 0.0, 1.0]
        atomic_write_csv(df, final)
        self.assertEqual(check_run_status(run, self.tmp_dir), "YARIM")
        final.write_bytes(original[final])
        self.assertEqual(check_run_status(run, self.tmp_dir), "TAMAMLANDI")

    def test_resume_after_interruption_reuses_completed_fold(self):
        run = {"exp_id": "INTERRUPTION_TEST", "variant": "C", "training_seed": 42, "control_seed": None,
               "perm_id": None, "lambda_aux": 0.1, "epochs": 1, "folds": list(range(5)), "save_models": True}
        reference = synthetic_oof()

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(1, 8)

            def forward(self, x):
                output = self.head(x)
                return output[:, :3], output[:, 3:]

        batch = (torch.ones(3, 1), torch.arange(3), torch.arange(3))

        def predict_from_fixture(model, fold):
            return reference.loc[fold.index, train_cv.PROB_COLS].to_numpy()

        ckpt = self.tmp_dir / "checkpoints" / "s42"
        with (patch.object(train_cv, "device", "cpu"),
              patch.object(train_cv, "DataLoader", return_value=[batch]),
              patch.object(train_cv, "tahmin", side_effect=predict_from_fixture) as predict,
              patch.object(sys, "argv", build_train_cmd(run, self.tmp_dir, False)[1:]),
              patch.object(train_cv, "AuxResNet18", side_effect=[TinyModel(), KeyboardInterrupt()]),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(KeyboardInterrupt):
                train_cv.main()
            self.assertEqual(predict.call_count, 1)

        first_fold = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in ckpt.glob("fold_0_*")}
        self.assertEqual(len(first_fold), 2)
        self.assertEqual(check_run_status(run, self.tmp_dir), "YARIM")

        with (patch.object(train_cv, "device", "cpu"),
              patch.object(train_cv, "DataLoader", return_value=[batch]),
              patch.object(train_cv, "tahmin", side_effect=predict_from_fixture) as predict,
              patch.object(sys, "argv", build_train_cmd(run, self.tmp_dir, True)[1:]),
              patch.object(train_cv, "AuxResNet18", side_effect=TinyModel) as model,
              contextlib.redirect_stdout(io.StringIO()) as output):
            train_cv.main()
            self.assertIn("[RESUME-ATLANDI] C_lam0.1 Seed 42 Fold 0", output.getvalue())
            self.assertEqual(model.call_count, 4)
            self.assertEqual([int(call.args[1].fold.iloc[0]) for call in predict.call_args_list], [1, 2, 3, 4])

        for path, original in first_fold.items():
            self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), original)
        self.assertEqual(check_run_status(run, self.tmp_dir), "TAMAMLANDI")


if __name__ == "__main__":
    unittest.main()
