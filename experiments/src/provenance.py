"""Fold devamı için çalıştırılan kodun, girdilerin ve ortamın kimliği."""

import hashlib
import json
import platform
import sys
from pathlib import Path
from urllib.parse import urlparse

CODE_FILES = (
    "train_cv.py", "dataset.py", "model_aux.py", "controls.py", "targets.py",
    "training_protocol.py", "preflight.py", "provenance.py", "run_manifest.py",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance_digest(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_balanced_provenance(record, signature):
    if not isinstance(record, dict):
        raise ValueError("Koşu köken kaydı eksik")
    if any(record.get(key) != signature[key] for key in ("split_csv_sha256", "targets_json_sha256")):
        raise ValueError("Split veya hedef kimliği köken kaydıyla uyuşmuyor")
    env = record.get("env", {})
    weights = record.get("imagenet", {})
    code = record.get("code_sha256", {})
    if not all(isinstance(value, dict) for value in (env, weights, code)):
        raise ValueError("Kod, ImageNet veya ortam köken kaydı geçersiz")
    if (record.get("image_count") != 560 or set(code) != set(CODE_FILES)
            or any(not isinstance(value, str) or len(value) != 64
                   for value in (*code.values(), record.get("images_sha256"), record.get("class_contract_sha256"), weights.get("sha256")))
            or env.get("device") != "cuda" or not all(env.get(key) for key in ("python", "pytorch", "torchvision", "cuda", "cudnn", "gpu"))):
        raise ValueError("Görüntü, kod, ImageNet veya CUDA köken kaydı geçersiz")


def capture_provenance(df, signature, device, gpu_name, *, require_cached_weights):
    import torch
    import torchvision
    from dataset import crop_path
    from model_aux import PRETRAINED_WEIGHTS
    from targets import CONTRACT

    src = Path(__file__).resolve().parent
    image_hashes = {name: sha256_file(Path(crop_path(name))) for name in df["yol"]}
    weight_url = PRETRAINED_WEIGHTS.url
    cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weight_url).path).name
    return {
        "code_sha256": {name: sha256_file(src / name) for name in CODE_FILES},
        "split_csv_sha256": signature["split_csv_sha256"],
        "images_sha256": provenance_digest(image_hashes),
        "image_count": len(image_hashes),
        "targets_json_sha256": signature["targets_json_sha256"],
        "class_contract_sha256": sha256_file(CONTRACT),
        "imagenet": {"weights": str(PRETRAINED_WEIGHTS), "url": weight_url,
                     "sha256": sha256_file(cached) if require_cached_weights else None},
        "env": {"python": sys.version.split()[0], "pytorch": str(torch.__version__),
                "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version() if device == "cuda" else None,
                "device": device, "gpu": gpu_name,
                "gpu_capability": list(torch.cuda.get_device_capability()) if device == "cuda" else None,
                "platform": platform.system(), "machine": platform.machine()},
    }
