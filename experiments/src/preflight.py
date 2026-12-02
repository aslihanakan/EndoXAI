"""Nihai eğitim öncesinde CUDA, veri ve disk erişimini sınar."""

import json
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile

from training_protocol import CONTROL_SEEDS, FOLDS

ROOT = Path(__file__).resolve().parents[2]


def require_cuda(torch):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA gerekli. Colab GPU çalışma zamanını ve CUDA uyumlu PyTorch kurulumunu kontrol edin.")
    try:
        index = torch.cuda.current_device()
        torch.empty(1, device=f"cuda:{index}")
        return torch.cuda.get_device_name(index)
    except (RuntimeError, OSError) as exc:
        raise RuntimeError(f"CUDA cihazına erişilemedi: {exc}") from exc


def check_dataset():
    from PIL import Image
    from dataset import CROPS_DIR, SINIFLAR, SPLIT_CSV, crop_path, load_split

    try:
        df = load_split(exclude_multi=True)
        identity = ["yol", "case_id", "group", "goruntu", "ann_id", "fold", "sinif", "y"]
        if len(df) != 560 or df[identity].isna().any().any() or not df["yol"].is_unique:
            raise ValueError("560 benzersiz, eksiksiz temiz örnek gerekli")
        cases = df[["case_id", "group"]].drop_duplicates()
        if len(cases) != 98 or not cases["case_id"].is_unique or not cases["group"].is_unique:
            raise ValueError("98 benzersiz vaka ve grup eşleşmesi gerekli")
        if set(df["fold"]) != set(FOLDS) or any(set(part["sinif"]) != set(SINIFLAR) for _, part in df.groupby("fold")):
            raise ValueError("0–4 fold'larının her biri üç sınıfı da içermeli")
        for key in ("case_id", "group", "goruntu", "ann_id"):
            if df.groupby(key)["fold"].nunique().gt(1).any():
                raise ValueError(f"{key} birden fazla fold'da bulunuyor")
    except (OSError, ValueError, KeyError, AssertionError, TypeError) as exc:
        raise RuntimeError(f"Split CSV doğrulanamadı ({SPLIT_CSV}): {exc}") from exc

    root = CROPS_DIR.resolve()
    paths = set()
    for name in df["yol"]:
        path = Path(crop_path(name)).resolve()
        if not path.is_relative_to(root) or path in paths:
            raise RuntimeError(f"Geçersiz veya yinelenen kırpma yolu: {path}")
        try:
            with Image.open(path) as image:
                image.load()
        except (OSError, ValueError, SyntaxError) as exc:
            raise RuntimeError(f"Görüntü okunamadı: {path} ({exc})") from exc
        paths.add(path)


def check_targets():
    import numpy as np
    from dataset import PROB_COLS, SINIFLAR
    from model_aux import AUX_DIM
    from targets import (RANDOM_CLASS_JSON, RANDOM_MEMBERSHIP_JSON, TARGETS_JSON,
                         check_contract, load_targets)

    try:
        contract = check_contract(SINIFLAR)
        classes = ["peritoneal", "ovarian", "deep"]
        if contract["image_class_ids"] != SINIFLAR or contract["image_prob_columns"] != PROB_COLS or contract["class_order"] != classes:
            raise ValueError("Sınıf sırası veya olasılık sütunları uyuşmuyor")
        primary = json.loads(TARGETS_JSON.read_text(encoding="utf-8"))
        if primary["class_order"] != classes or primary["class_to_index"] != {name: i for i, name in enumerate(classes)}:
            raise ValueError("Ana hedef sınıf sırası uyuşmuyor")
        pathways = primary["pathway_order"]
        names = primary["pathway_names"]
        if any(not isinstance(items, list) or len(items) != AUX_DIM or len(set(items)) != AUX_DIM
               or not all(isinstance(item, str) and item.strip() for item in items) for items in (pathways, names)):
            raise ValueError("Yolak sırası ve adları beş benzersiz koordinat içermeli")
        gene_sets = json.loads(TARGETS_JSON.with_name("pathway_gene_sets.json").read_text(encoding="utf-8"))
        if [gene_sets[pathway]["name"] for pathway in pathways] != names:
            raise ValueError("Yolak kimlikleri gen kümesi sözleşmesindeki adlarla uyuşmuyor")
        features = [f"random_feature_{i + 1}" for i in range(AUX_DIM)]
        for path, order in ((RANDOM_CLASS_JSON, features), (RANDOM_MEMBERSHIP_JSON, pathways)):
            control = json.loads(path.read_text(encoding="utf-8"))
            if control["class_order"] != classes or control["coordinate_order"] != order:
                raise ValueError(f"{path.name}: sınıf veya koordinat sırası uyuşmuyor")
        checks = [("C", 11, names)]
        for seed in CONTROL_SEEDS:
            checks.extend([("D_random_class", seed, features), ("D_random_membership", seed, pathways)])
        for variant, seed, order in checks:
            matrix, coordinates = load_targets(variant=variant, control_seed=seed, legacy_scale=False)
            if matrix.shape != (len(classes), AUX_DIM) or not np.isfinite(matrix).all() or coordinates != order:
                raise ValueError(f"{variant} (seed {seed}): hedef boyutu, değerleri veya koordinat sırası uyuşmuyor")
    except (OSError, ValueError, KeyError, AssertionError, TypeError) as exc:
        raise RuntimeError(f"Sınıf/yolak sözleşmesi doğrulanamadı: {exc}") from exc


def check_output_dir(directory: Path):
    try:
        directory = directory.resolve()
        protected = (ROOT / "data", ROOT / "external", ROOT / "backend" / "models",
                     ROOT / "experiments" / "runs" / "A_ref")
        if any(directory.is_relative_to(path.resolve()) for path in protected):
            raise OSError("korunan proje dizini")
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=directory, prefix=".endoxai-preflight-") as probe:
            probe.write(b"EndoXAI")
            probe.flush()
    except OSError as exc:
        raise RuntimeError(f"Çıktı dizini yazılamıyor: {directory} ({exc})") from exc


def training_cuda():
    try:
        torch = import_module("torch")
        for name in ("torchvision", "numpy", "pandas", "PIL.Image", "sklearn.metrics"):
            import_module(name)
    except (ImportError, OSError, RuntimeError) as exc:
        raise RuntimeError(f"Eğitim bağımlılıkları yüklenemedi. requirements_train.txt: {exc}") from exc
    return require_cuda(torch)


def run_preflight(output_dirs):
    gpu = training_cuda()
    from model_aux import PRETRAINED_WEIGHTS

    check_dataset()
    check_targets()
    for directory in output_dirs:
        check_output_dir(directory)
    try:
        PRETRAINED_WEIGHTS.get_state_dict(progress=False, check_hash=True)
    except Exception as exc:
        raise RuntimeError(f"ResNet18 ImageNet ağırlıkları yüklenemedi ({PRETRAINED_WEIGHTS.url}): {exc}") from exc
    print(f"Preflight başarılı | Cihaz: cuda | GPU: {gpu} | 560 görüntü, 98 vaka, 5 fold")
    return gpu
