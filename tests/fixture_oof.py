"""Sentetik olasılıklar, gerçek split'in kimlik ve fold şemasıyla test edilir."""

import numpy as np

from dataset import PROB_COLS, load_split
from provenance import CODE_FILES


def synthetic_oof(seed=100):
    split = load_split(exclude_multi=True)
    scores = np.random.default_rng(seed).uniform(0.1, 1.0, (len(split), len(PROB_COLS)))
    split[PROB_COLS] = scores / scores.sum(axis=1, keepdims=True)
    return split


def synthetic_provenance(signature):
    digest = "a" * 64
    return {"code_sha256": dict.fromkeys(CODE_FILES, digest), "images_sha256": digest, "image_count": 560,
            "split_csv_sha256": signature["split_csv_sha256"], "targets_json_sha256": signature["targets_json_sha256"],
            "class_contract_sha256": digest, "imagenet": {"sha256": digest, "weights": "synthetic", "url": "synthetic"},
            "env": {"device": "cuda", "gpu": "synthetic", "python": "synthetic", "pytorch": "synthetic",
                    "torchvision": "synthetic", "cuda": "synthetic", "cudnn": "synthetic"}}
