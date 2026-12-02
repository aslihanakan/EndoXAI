"""Yolak hedefleri: cnn_pathway_targets.json'u yükler ve sınıf sırasını doğrular.

Hedefler SINIF DÜZEYİNDE sabit 5 boyutlu vektörlerdir (Gülçin, GSE141549). Görüntüden ölçülmüş
değerler değildir ve olasılık/yolak aktivitesi/klinik risk puanı değildir; yalnızca eğitimde
yardımcı hedef olarak kullanılır.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "contract" / "class_order.json"
TARGETS_JSON = ROOT / "data" / "pathway" / "cnn_pathway_targets.json"
RANDOM_CLASS_JSON = ROOT / "data" / "pathway" / "random_class_target_controls.json"
RANDOM_MEMBERSHIP_JSON = ROOT / "data" / "pathway" / "random_membership_controls.json"

SUPPORTED_CONTROL_SEEDS = [11, 22, 33, 44, 55]


def check_contract(image_class_ids):
    """Görüntü tarafı sınıf sırası ile contract/class_order.json uyuşmuyorsa hata verir."""
    c = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert list(image_class_ids) == c["image_class_ids"], (
        f"Görüntü sınıf sırası {list(image_class_ids)} != contract {c['image_class_ids']}")
    return c


def load_control_targets(control_type: str, control_seed: int = 11):
    """Gülçin'in kontrol hedeflerini JSON dosyalarından doğrudan yükler.

    control_type: 'random_class' (veya 'D_random_class') ya da 'random_membership' (veya 'D_random_membership')
    control_seed: 11, 22, 33, 44 veya 55
    """
    c = json.loads(CONTRACT.read_text(encoding="utf-8"))
    if control_seed not in SUPPORTED_CONTROL_SEEDS:
        raise ValueError(
            f"Desteklenmeyen control seed: {control_seed}. Desteklenenler: {SUPPORTED_CONTROL_SEEDS}")

    ctype = control_type.replace("D_", "").lower()
    if ctype in ("random_class", "randclass"):
        if not RANDOM_CLASS_JSON.exists():
            raise FileNotFoundError(f"Kontrol dosyası bulunamadı: {RANDOM_CLASS_JSON}")
        js = json.loads(RANDOM_CLASS_JSON.read_text(encoding="utf-8"))
        assert js["class_order"] == c["class_order"], (
            f"Sınıf sırası uyuşmuyor: {js['class_order']} != {c['class_order']}")
        s_key = str(control_seed)
        assert s_key in js["controls_by_seed"], (
            f"Seed {s_key} kontrol dosyasında yok: {list(js['controls_by_seed'].keys())}")
        T = np.array(js["controls_by_seed"][s_key], dtype=np.float32)
        assert T.shape == (3, 5), f"Beklenmeyen matris boyutu: {T.shape}"
        assert np.all(np.isfinite(T)), "Kontrol matrisinde geçersiz (NaN/inf) değer"
        return T, js.get("coordinate_order", [f"random_feature_{i+1}" for i in range(5)])

    elif ctype in ("random_membership", "randmem"):
        if not RANDOM_MEMBERSHIP_JSON.exists():
            raise FileNotFoundError(f"Kontrol dosyası bulunamadı: {RANDOM_MEMBERSHIP_JSON}")
        js = json.loads(RANDOM_MEMBERSHIP_JSON.read_text(encoding="utf-8"))
        assert js["class_order"] == c["class_order"], (
            f"Sınıf sırası uyuşmuyor: {js['class_order']} != {c['class_order']}")
        s_key = str(control_seed)
        assert s_key in js["controls_by_seed"], (
            f"Seed {s_key} kontrol dosyasında yok: {list(js['controls_by_seed'].keys())}")
        entry = js["controls_by_seed"][s_key]
        raw_mat = entry["targets"] if isinstance(entry, dict) else entry
        T = np.array(raw_mat, dtype=np.float32)
        assert T.shape == (3, 5), f"Beklenmeyen matris boyutu: {T.shape}"
        assert np.all(np.isfinite(T)), "Kontrol matrisinde geçersiz (NaN/inf) değer"
        return T, js.get("coordinate_order", [f"pathway_{i+1}" for i in range(5)])

    else:
        raise ValueError(f"Bilinmeyen kontrol türü: {control_type}")


def load_targets(variant: str = "C", control_seed: int = 11, legacy_scale: bool = False, scale: bool = None):
    """(T, yolak_adları) döndürür. T: (3, 5) float32, satır = sınıf (peritoneal, ovarian, deep).

    variant in ('D_random_class', 'D_random_membership') ise ilgili kontrol JSON'ından hedefleri çeker.
    Diğer durumlarda cnn_pathway_targets.json içerisindeki targets matrisi varsayılan olarak doğrudan kullanılır.
    İlave merkezleme, Z-score, varyans veya RMS ölçeklendirmesi (0.22'ye bölme) uygulanmaz;
    çünkü hedefler GSE141549 üzerinde sınıf dengeli katılımcı düzeyinde zaten standartlaştırılmıştır.

    legacy_scale=True: eski deneyleri tekrarlayabilmek için tutulan geriye dönük uyumluluk seçeneğidir.
    """
    if variant in ("D_random_class", "D_random_membership"):
        return load_control_targets(variant, control_seed=control_seed)

    if scale is not None:
        legacy_scale = scale
    if not TARGETS_JSON.exists():
        raise FileNotFoundError(f"Hedef dosyası bulunamadı: {TARGETS_JSON}")
    c = json.loads(CONTRACT.read_text(encoding="utf-8"))
    js = json.loads(TARGETS_JSON.read_text(encoding="utf-8"))
    assert js["class_order"] == c["class_order"], (
        f"Sınıf sırası uyuşmuyor: hedefler {js['class_order']} != contract {c['class_order']}")
    assert js["class_to_index"] == {k: i for i, k in enumerate(c["class_order"])}, "class_to_index uyuşmuyor"
    T = np.array(js["targets"], dtype=np.float64)
    assert T.shape == (3, len(js["pathway_order"])), f"Beklenmeyen hedef şekli: {T.shape}"
    assert np.all(np.isfinite(T)), "Hedef matrisinde geçersiz (NaN/inf) değer"
    if legacy_scale:
        T = T - T.mean(0, keepdims=True)
        T = T / np.sqrt((T ** 2).mean())
    return T.astype(np.float32), js["pathway_names"]


def class_distances(T):
    """Sınıf vektörleri arası öklid mesafeleri (raporda geometri tartışması için)."""
    names = ["peritoneal", "ovarian", "deep"]
    out = {}
    for i in range(3):
        for j in range(i + 1, 3):
            out[f"{names[i]}-{names[j]}"] = float(np.linalg.norm(T[i] - T[j]))
    return out


if __name__ == "__main__":
    for leg in (False, True):
        T, names = load_targets(legacy_scale=leg)
        d = class_distances(T)
        print(f"legacy_scale={leg}", {k: round(v, 3) for k, v in d.items()}, "| en yakın:", min(d, key=d.get))