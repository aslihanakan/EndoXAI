"""Published class-level pathway profiles and auxiliary-output labels."""

import math
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

if __package__:
    from .balanced import CLASS_IDS, CONTRACT, ArtifactError, read_json
else:
    from balanced import CLASS_IDS, CONTRACT, ArtifactError, read_json

TARGETS = Path(__file__).resolve().parents[1] / "data/pathway/cnn_pathway_targets.json"
router = APIRouter(tags=["Biological reference"])


@lru_cache(maxsize=1)
def pathway_data():
    contract = read_json(CONTRACT)
    data = read_json(TARGETS)
    classes = contract["class_order"]
    order, names, values = data["pathway_order"], data["pathway_names"], data["targets"]
    if (tuple(contract["image_class_ids"]) != CLASS_IDS or classes != ["peritoneal", "ovarian", "deep"]
            or data["class_order"] != classes or data["class_to_index"] != dict(zip(classes, range(3)))
            or len(order) != 5 or len(set(order)) != 5 or len(names) != 5 or len(values) != 3
            or any(len(row) != 5 or any(type(v) not in (float, int) or not math.isfinite(v) for v in row) for row in values)):
        raise ArtifactError("Invalid class-level pathway contract")
    return data


def coordinates(values):
    data = pathway_data()
    return [{"id": pathway_id, "name": name, "value": float(value)}
            for pathway_id, name, value in zip(data["pathway_order"], data["pathway_names"], values, strict=True)]


def class_reference(index):
    data = pathway_data()
    return {"type": "class_level_reference_profile", "source": "GSE141549",
            "lesion_type": data["class_order"][index], "image_class_id": CLASS_IDS[index],
            "values": coordinates(data["targets"][index]),
            "interpretation": "Class-level transcriptomic reference from a separate cohort; not a patient measurement."}


def auxiliary_prediction(values):
    if values is None:
        return None
    return {"type": "image_model_auxiliary_output", "aggregation": "arithmetic_mean_of_raw_member_outputs",
            "values": coordinates(values),
            "interpretation": "Exploratory regression outputs on the training-target scale; no patient-level molecular validation."}


@router.get("/api/gene/pathways", summary="Get the five pathway reference values for a lesion class",
            responses={200: {"description": "Five {id, name, value} entries in the original target order"},
                       422: {"description": "Unknown lesion type"}, 503: {"description": "Reference profile unavailable"}})
def get_pathways(lesion_type: str = Query(description="peritoneal, ovarian, or deep. Image labels peritoneum, ovar, tie, and DIE are accepted.")):
    """Return the unmodified GSE141549 class-level reference from the frozen JSON."""
    label = lesion_type.strip().lower()
    aliases = {"peritoneal": 0, "peritoneum": 0, "ovarian": 1, "ovar": 1, "deep": 2, "tie": 2, "die": 2}
    if label not in aliases:
        raise HTTPException(422, detail={"code": "INVALID_LESION_TYPE", "message": "Use peritoneal, ovarian, or deep."})
    try:
        return class_reference(aliases[label])
    except (OSError, ValueError, KeyError, TypeError, ArtifactError) as exc:
        raise HTTPException(503, detail={"code": "PATHWAYS_UNAVAILABLE", "message": "The reference profile is unavailable."}) from exc
