"""EndoXAI Birim Testleri: Model Mimarisi, Hedef Matrisi ve Sözleşme Doğrulaması.
"""
import json
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "src"))

from model_aux import AuxResNet18
import targets
from targets import (
    check_contract, load_targets, load_control_targets,
    CONTRACT, TARGETS_JSON, RANDOM_CLASS_JSON, RANDOM_MEMBERSHIP_JSON,
    SUPPORTED_CONTROL_SEEDS
)
from controls import PERMS, VARIANTS, CONTROL_SEEDS, build_variant
from dataset import SINIFLAR


class TestEndoXAIContractAndModel(unittest.TestCase):
    def test_class_and_pathway_contract(self):
        """Görev 4: Sınıf ve yolak sözleşmesi, şema ve 3x5 hedef matrisi doğrulaması."""
        contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
        targets_js = json.loads(TARGETS_JSON.read_text(encoding="utf-8"))

        expected_class_order = ["peritoneal", "ovarian", "deep"]
        expected_image_class_ids = ["peritoneum", "ovar", "tie"]
        expected_pathways = [
            "Extracellular matrix organization",
            "Cell Cycle, Mitotic",
            "COPI-dependent Golgi-to-ER retrograde traffic",
            "Signaling by GPCR",
            "Biological oxidations"
        ]

        # 1. Sınıf sırası doğrulaması
        self.assertEqual(contract["class_order"], expected_class_order)
        self.assertEqual(contract["image_class_ids"], expected_image_class_ids)
        self.assertEqual(targets_js["class_order"], expected_class_order)

        # 2. Yolak sırası ve adları doğrulaması
        self.assertEqual(targets_js["pathway_names"], expected_pathways)

        # 3. 3x5 hedef matrisi doğrulaması
        raw_targets = np.array(targets_js["targets"], dtype=np.float32)
        self.assertEqual(raw_targets.shape, (3, 5))
        self.assertTrue(np.all(np.isfinite(raw_targets)))

    def test_raw_target_loading_equality(self):
        """Görev 1: load_targets varsayılanının doğrudan JSON hedeflerini (ölçeksiz) yüklemesi."""
        targets_js = json.loads(TARGETS_JSON.read_text(encoding="utf-8"))
        expected_targets = np.array(targets_js["targets"], dtype=np.float32)

        # Varsayılan çağrı (legacy_scale=False)
        T_default, pathway_names = load_targets()
        self.assertEqual(T_default.shape, (3, 5))
        self.assertTrue(np.allclose(T_default, expected_targets, atol=1e-7))
        self.assertTrue(np.array_equal(T_default, expected_targets))

        # Legacy ölçekleme ile ham arasındaki fark kontrolü (~0.22 böleni)
        T_legacy, _ = load_targets(legacy_scale=True)
        self.assertFalse(np.allclose(T_legacy, expected_targets))
        # Ortalama RMS böleninin ~0.22 olduğunu doğrula
        self.assertAlmostEqual(float(np.sqrt(((expected_targets - expected_targets.mean(0)) ** 2).mean())), 0.2243, places=3)

    def test_model_aux_architecture(self):
        """Görev 3: ResNet18 omurga, 3 sınıflı classification head, 5 boyutlu lineer aux head."""
        model = AuxResNet18(n_classes=3, aux_dim=5)
        model.eval()

        dummy_x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            logits, aux = model(dummy_x)

        # Boyut kontrolleri
        self.assertEqual(logits.shape, (4, 3))
        self.assertEqual(aux.shape, (4, 5))

        # Auxiliary head'in lineer olması (sigmoid/softmax içermemesi: serbest reel sayı aralığı)
        # weights lineer katmandır
        self.assertIsInstance(model.aux, nn.Linear)
        self.assertEqual(model.aux.out_features, 5)

    def test_data_flow_and_variant_targets(self):
        """Görev 3: C varyantında gerçek sınıfın yolak vektörü, D_perm'de yalnızca yardımcı hedeflerin değişmesi."""
        T, _ = load_targets()
        y_train = np.array([0, 1, 2, 0, 1, 2])

        # C varyantı: hedefler ve gerçek etiketler birebir korunur
        T_c, aux_idx_c = build_variant("C", T, y_train)
        self.assertTrue(np.array_equal(T_c, T))
        self.assertTrue(np.array_equal(aux_idx_c, y_train))

        # D_perm varyantı: gerçek etiket y_train ASLA değişmez, T_used permüte edilir
        for perm_id in range(len(PERMS)):
            T_d, aux_idx_d = build_variant("D_perm", T, y_train, perm_id=perm_id)
            self.assertTrue(np.array_equal(aux_idx_d, y_train), "D_perm gerçek sınıf etiketini değiştirmemelidir!")
            # T_d permüte edilmiştir
            p = list(PERMS[perm_id])
            self.assertTrue(np.array_equal(T_d, T[p]))
            # Hiçbir sınıf kendi hedefini almamalı (derangement)
            for c in range(3):
                self.assertNotEqual(p[c], c, f"Perm {perm_id} sınıf {c}'yi sabit bırakamaz!")

    def test_d1_d2_permutations_exact(self):
        """Görev 5: D1 ve D2 permütasyonlarının tam olarak (1,2,0) ve (2,0,1) olması."""
        self.assertEqual(len(PERMS), 2)
        self.assertEqual(PERMS[0], (1, 2, 0))
        self.assertEqual(PERMS[1], (2, 0, 1))

    def test_valid_control_seeds_and_schemas(self):
        """Görev 5: Geçerli control seed'ler (11,22,33,44,55), 3x5 boyut, sonlu değerler, JSON eşitliği."""
        expected_class_order = ["peritoneal", "ovarian", "deep"]
        expected_pathways = ["R-HSA-1474244", "R-HSA-69278", "R-HSA-6811434", "R-HSA-372790", "R-HSA-211859"]

        rc_json = json.loads(RANDOM_CLASS_JSON.read_text(encoding="utf-8"))
        rm_json = json.loads(RANDOM_MEMBERSHIP_JSON.read_text(encoding="utf-8"))

        self.assertEqual(rc_json["class_order"], expected_class_order)
        self.assertEqual(rm_json["class_order"], expected_class_order)
        self.assertEqual(rm_json["coordinate_order"], expected_pathways)

        for cs in SUPPORTED_CONTROL_SEEDS:
            # 1. D_random_class
            T_rc, names_rc = load_targets(variant="D_random_class", control_seed=cs)
            self.assertEqual(T_rc.shape, (3, 5))
            self.assertTrue(np.all(np.isfinite(T_rc)))
            expected_rc = np.array(rc_json["controls_by_seed"][str(cs)], dtype=np.float32)
            self.assertTrue(np.array_equal(T_rc, expected_rc))

            # 2. D_random_membership
            T_rm, names_rm = load_targets(variant="D_random_membership", control_seed=cs)
            self.assertEqual(T_rm.shape, (3, 5))
            self.assertTrue(np.all(np.isfinite(T_rm)))
            self.assertEqual(names_rm, expected_pathways)
            expected_rm = np.array(rm_json["controls_by_seed"][str(cs)]["targets"], dtype=np.float32)
            self.assertTrue(np.array_equal(T_rm, expected_rm))

    def test_invalid_control_seed_rejected(self):
        """Görev 5: Geçersiz control seed değerlerinin reddedilmesi."""
        for bad_seed in [0, 42, 99, -1]:
            with self.assertRaises(ValueError):
                load_targets(variant="D_random_class", control_seed=bad_seed)
            with self.assertRaises(ValueError):
                load_targets(variant="D_random_membership", control_seed=bad_seed)

    def test_missing_control_file_handling(self):
        """Görev 5: Eksik kontrol dosyası durumunda FileNotFoundError fırlatılması."""
        fake_path = Path("non_existent_control_file_xyz.json")
        with patch.object(targets, "RANDOM_CLASS_JSON", fake_path):
            with self.assertRaises(FileNotFoundError):
                load_targets(variant="D_random_class", control_seed=11)
        with patch.object(targets, "RANDOM_MEMBERSHIP_JSON", fake_path):
            with self.assertRaises(FileNotFoundError):
                load_targets(variant="D_random_membership", control_seed=11)

    def test_backward_compatibility_A_and_C(self):
        """Görev 5: A ve C varyantlarının geriye dönük uyumluluğu."""
        T_default, _ = load_targets()
        T_a, _ = load_targets(variant="A")
        T_c, _ = load_targets(variant="C")
        self.assertTrue(np.array_equal(T_default, T_a))
        self.assertTrue(np.array_equal(T_default, T_c))

        y = np.array([0, 1, 2, 0])
        for v in ["A", "C", "D_random_class", "D_random_membership"]:
            T_u, aux_u = build_variant(v, T_default, y)
            self.assertTrue(np.array_equal(T_u, T_default))
            self.assertTrue(np.array_equal(aux_u, y))

    def test_control_seed_vs_training_seed_independence(self):
        """Görev 5: Control seed ile training seed bağımsızlığı."""
        # Farklı control seed'ler farklı hedef matrisleri üretir
        T_rc11, _ = load_targets(variant="D_random_class", control_seed=11)
        T_rc22, _ = load_targets(variant="D_random_class", control_seed=22)
        self.assertFalse(np.array_equal(T_rc11, T_rc22))

        T_rm11, _ = load_targets(variant="D_random_membership", control_seed=11)
        T_rm22, _ = load_targets(variant="D_random_membership", control_seed=22)
        self.assertFalse(np.array_equal(T_rm11, T_rm22))

        # C varyantı control_seed'den bağımsızdır (her zaman gerçek hedefleri döner)
        T_c11, _ = load_targets(variant="C", control_seed=11)
        T_c55, _ = load_targets(variant="C", control_seed=55)
        self.assertTrue(np.array_equal(T_c11, T_c55))

    def test_evaluate_paired_bootstrap_and_grouping(self):
        """Görev 6: evaluate.py'nin C-A, C-D1, C-D2, C-D_random_class, C-D_random_membership karşılaştırmalarını
        ve çoklu seed gruplamasını pseudo-replication olmadan desteklemesi."""
        from evaluate import paired_bootstrap
        from fixture_oof import synthetic_oof

        df_base = synthetic_oof()

        # Sentetik C (biraz daha iyi) ve D kontrol setleri (aynı hasta gruplarıyla)
        df_c = df_base.copy()
        df_d1 = df_base.copy()
        df_d2 = df_base.copy()
        df_rc11 = df_base.copy()
        df_rc22 = df_base.copy()

        # Sentetik olasılık farkı oluştur (C > A)
        rng = np.random.default_rng(123)
        noise = rng.uniform(0.0, 0.05, size=len(df_c))
        for j, col in enumerate(["p_peritoneum", "p_ovar", "p_tie"]):
            mask = (df_c["y"] == j)
            df_c.loc[mask, col] = np.clip(df_c.loc[mask, col] + noise[mask], 0.0, 1.0)
        df_c[["p_peritoneum", "p_ovar", "p_tie"]] = df_c[["p_peritoneum", "p_ovar", "p_tie"]].div(
            df_c[["p_peritoneum", "p_ovar", "p_tie"]].sum(axis=1), axis=0)

        runs = {
            "A": [df_base],
            "D1": [df_d1],
            "D2": [df_d2],
            "D_random_class_grouped": [df_rc11, df_rc22],
        }
        bs = paired_bootstrap([df_c], runs, B=50, seed=42, ref_minus_run=True)
        for k in ["A", "D1", "D2", "D_random_class_grouped"]:
            self.assertIn(k, bs)
            self.assertGreater(bs[k]["n_boot"], 0)
            m, lo, hi = bs[k]["dAUROC"]
            self.assertGreaterEqual(m, 0.0)
            self.assertLessEqual(lo, m)
            self.assertGreaterEqual(hi, m)


if __name__ == "__main__":
    unittest.main()
