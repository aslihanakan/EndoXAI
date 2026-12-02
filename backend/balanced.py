"""Inference for the frozen balanced_v1 crop classifiers."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path, PurePosixPath
from threading import Lock

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/runs/balanced_v1"
MANIFEST = ROOT / "experiments/configs/experiment_manifest.json"
CONTRACT = ROOT / "contract/class_order.json"
CLASS_IDS = ("peritoneum", "ovar", "tie")
CLASS_LABELS = dict(zip(CLASS_IDS, ("Peritoneal", "Ovarian", "DIE")))
SEEDS = (42, 43, 44)
FOLDS = (0, 1, 2, 3, 4)
MODEL_IDS = ("A_gpu", "C")
CROP_SIZE = 224
CROP_TRANSFORM = transforms.Compose([
    transforms.Resize((CROP_SIZE, CROP_SIZE)), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
_load_lock = Lock()


class ArtifactError(RuntimeError):
    """A required research artifact failed its integrity check."""


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CropClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(features, len(CLASS_IDS))
        self.aux = nn.Linear(features, 5)

    def forward(self, x):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(x))))
        activation = b.layer4(b.layer3(b.layer2(b.layer1(x))))
        features = torch.flatten(b.avgpool(activation), 1)
        return b.fc(features), self.aux(features), activation


@lru_cache(maxsize=1)
def checkpoint_catalog():
    contract = read_json(CONTRACT)
    if tuple(contract["image_class_ids"]) != CLASS_IDS or contract["class_order"] != ["peritoneal", "ovarian", "deep"]:
        raise ArtifactError("Unexpected image class order in the experiment contract")
    manifest = read_json(MANIFEST)
    fixed = manifest["fixed_hyperparameters"]
    if (fixed["backbone"], fixed["epochs"], fixed["lr"], fixed["cv_folds"]) != (
        "ResNet18 (ImageNet)", 20, 0.0001, list(FOLDS)
    ):
        raise ArtifactError("Unexpected balanced model architecture or protocol")
    catalog = {}
    for row in manifest["runs"]:
        group, seed = row["group"], row["training_seed"]
        if group not in MODEL_IDS:
            continue
        variant, folder, lam = ("A", "A_gpu", 0.0) if group == "A_gpu" else ("C", "C_lam0.1", 0.1)
        expected = {"variant": variant, "training_seed": seed, "control_seed": None, "perm_id": None,
                    "lambda_aux": lam, "epochs": 20, "folds": list(FOLDS), "save_models": True,
                    "outdir": f"experiments/runs/balanced_v1/{folder}/s{seed}"}
        if seed not in SEEDS or (group, seed) in catalog or any(row.get(k) != v for k, v in expected.items()):
            raise ArtifactError("Unexpected classifier entry in the balanced manifest")
        catalog[group, seed] = row
    if set(catalog) != {(group, seed) for group in MODEL_IDS for seed in SEEDS}:
        raise ArtifactError("The balanced manifest is missing classifier runs")
    return catalog


@lru_cache(maxsize=30)
def _load_checkpoint(model_id, seed, fold):
    row = checkpoint_catalog()[model_id, seed]
    base = ROOT / PurePosixPath(row["outdir"])
    checkpoint_dir = base / "checkpoints" / f"s{seed}"
    meta = read_json(checkpoint_dir / f"fold_{fold}_meta.json")
    config = read_json(checkpoint_dir / "run_config.json")
    signature = meta["signature"]
    required = {key: row[key] for key in ("variant", "training_seed", "control_seed", "perm_id", "lambda_aux", "epochs", "save_models")}
    required.update(lr=0.0001, batch_size=16, test_batch_size=32, legacy_scale=False)
    if (meta["exp_id"] != row["exp_id"] or config["exp_id"] != row["exp_id"] or meta["fold"] != fold
            or meta["completed"] is not True or any(signature.get(k) != v for k, v in required.items())
            or any(config.get(k) != v for k, v in signature.items())
            or config["provenance"]["class_contract_sha256"] != sha256(CONTRACT)):
        raise ArtifactError("Classifier checkpoint metadata does not match the frozen experiment")
    label = "A" if model_id == "A_gpu" else "C_lam0.1"
    weights = base / f"cv_kirpma_resnet18_lr0.0001_ep20_ex1_{label}_s{seed}_fold{fold}.pt"
    if sha256(weights) != meta["model_pt_sha256"]:
        raise ArtifactError("Classifier checkpoint checksum mismatch")
    model = CropClassifier()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True, mmap=True), strict=True)
    return model.eval().requires_grad_(False)


def members(model_id, fold):
    fold_ids = FOLDS if fold is None else (fold,)
    for seed in SEEDS:
        for fold_id in fold_ids:
            with _load_lock:
                model = _load_checkpoint(model_id, seed, fold_id)
            yield model


def model_metadata(model_id, fold):
    fold_ids = list(FOLDS) if fold is None else [fold]
    return {"id": model_id, "version": "balanced_v1", "architecture": "ResNet18", "device": "cpu",
            "training_seeds": list(SEEDS), "folds": fold_ids, "n_models": len(SEEDS) * len(fold_ids),
            "aggregation": "arithmetic_mean_of_member_softmax_scores",
            "fold_policy": "all_folds" if fold is None else "user_supplied_fold",
            "auxiliary_loss_weight": 0.0 if model_id == "A_gpu" else 0.1,
            "class_order": list(CLASS_IDS), "input_size": [CROP_SIZE, CROP_SIZE],
            "preprocessing": "RGB, bilinear resize, ImageNet mean and standard deviation"}


def predict_scores(models_for_request, x, include_auxiliary):
    scores, auxiliary = [], []
    with torch.inference_mode():
        for member in models_for_request:
            logits, aux, _ = member(x)
            scores.append(logits.softmax(1)[0].numpy())
            if include_auxiliary:
                auxiliary.append(aux[0].numpy())
    return np.mean(scores, axis=0, dtype=np.float64), np.mean(auxiliary, axis=0, dtype=np.float64) if auxiliary else None


def _normalize(cam):
    cam = cam - cam.min()
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def ensemble_gradcam(models_for_request, x, target):
    maps = []
    with torch.enable_grad():
        for member in models_for_request:
            logits, _, activation = member(x.detach().clone().requires_grad_(True))
            gradient, = torch.autograd.grad(logits[0, target], activation)
            cam = (gradient.mean((2, 3), keepdim=True) * activation).sum(1, keepdim=True).relu()
            cam = F.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            maps.append(_normalize(cam.detach().numpy()))
    return _normalize(np.mean(maps, axis=0))
