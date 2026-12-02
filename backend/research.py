"""Read-only API view of the existing scientific analysis files."""

import csv
import math
from functools import lru_cache

from fastapi import APIRouter, HTTPException

if __package__:
    from .balanced import MANIFEST, RESULTS, ROOT, read_json, sha256
else:
    from balanced import MANIFEST, RESULTS, ROOT, read_json, sha256

router = APIRouter(tags=["Research results"])
EXTENDED = ROOT / "experiments/results/balanced_v1_extended"
GROUPS = ("A_gpu", "C", "D1", "D2", "D_random_class", "D_random_membership")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite research metric")
    return result


@lru_cache(maxsize=1)
def research_results():
    analysis = RESULTS / "analysis"
    report = read_json(analysis / "report.json")
    manifest = read_json(MANIFEST)
    runs = csv_rows(analysis / "run_metrics.csv")
    expected = {row["exp_id"]: row for row in manifest["runs"]}
    if (report["manifest_sha256"] != sha256(MANIFEST) or report["total_runs"] != 30
            or report["total_folds"] != 150 or report["reference"] != "A_gpu" or len(runs) != 30
            or {r["exp_id"] for r in runs} != expected.keys()):
        raise ValueError("Incomplete or mismatched research results")
    for run in runs:
        planned = expected[run["exp_id"]]
        if (run["group"] != planned["group"] or number(run["training_seed"]) != planned["training_seed"]
                or (number(run["control_seed"]) if run["control_seed"] else None) != planned["control_seed"]):
            raise ValueError("Research run identity does not match the manifest")

    summary = csv_rows(analysis / "summary.csv")
    metric_names = ("macro_auroc", "die_ap", "macro_f1", "balanced_accuracy", "auroc_tie",
                    "auroc_peritoneum", "auroc_ovar", "ap_peritoneum", "ap_ovar")
    extended = {row["group"]: row for row in csv_rows(EXTENDED / "training_seed_summary.csv")}
    model_comparison, die_metrics = [], []
    for group in GROUPS:
        main = {row["metric"]: {"mean": number(row["mean"]), "sd": number(row["std"])}
                for row in summary if row["group"] == group and row["axis"] == "training_seed"}
        metrics = {name: main[name] for name in metric_names}
        extra = extended[group]
        for name in ("macro_auroc", "die_ap", "macro_f1"):
            if abs(number(extra[f"{name}_mean"]) - main[name]["mean"]) > 1e-12:
                raise ValueError("Exploratory tables do not match the prespecified results")
        def extra_metric(name):
            return {"mean": number(extra[f"{name}_mean"]), "sd": number(extra[f"{name}_std"])}

        model_comparison.append({"model": group, "n_runs": sum(r["group"] == group for r in runs),
                                 "n_training_seeds": 3, "metrics": metrics,
                                 "exploratory_metrics": {"macro_ap": extra_metric("macro_ap")}})
        die_metrics.append({"model": group, "unit": "crop", "auroc": metrics["auroc_tie"], "ap": metrics["die_ap"],
                            "exploratory_metrics": {name: extra_metric(f"die_{name}") for name in ("precision", "recall", "f1")}})

    bootstrap = [{**{k: row[k] for k in ("comparison", "metric")},
                  **{k: number(row[k]) for k in ("estimate", "bootstrap_mean", "ci95_low", "ci95_high")},
                  **{k: int(row[k]) for k in ("n_boot", "requested_boot")}}
                 for row in csv_rows(analysis / "paired_bootstrap.csv")]
    expected_pairs = {(f"C - {group}", metric) for group in GROUPS if group != "C" for metric in ("macro_auroc", "die_ap")}
    report_rows = {(r["comparison"], r["metric"]): r for r in report["comparisons"]}
    if (len(bootstrap) != 10 or len(report["comparisons"]) != 10
            or {(r["comparison"], r["metric"]) for r in bootstrap} != expected_pairs
            or report_rows.keys() != expected_pairs
            or any(abs(row[key] - report_rows[row["comparison"], row["metric"]][key]) > 1e-12
                   for row in bootstrap for key in row.keys() - {"comparison", "metric"})):
        raise ValueError("Incomplete or mismatched bootstrap results")

    seed_rows = csv_rows(analysis / "seed_metrics.csv")
    seed_metrics = [{"model": row["group"], "axis": row["axis"], "seed": int(row["seed"]),
                     "macro_auroc": number(row["macro_auroc"]), "die_ap": number(row["die_ap"])} for row in seed_rows]
    expected_seeds = {(group, "training_seed", seed) for group in GROUPS for seed in (42, 43, 44)}
    expected_seeds.update((group, "control_seed", seed) for group in GROUPS[-2:] for seed in (11, 22, 33))
    if (len(seed_metrics) != len(expected_seeds)
            or {(r["model"], r["axis"], r["seed"]) for r in seed_metrics} != expected_seeds):
        raise ValueError("Incomplete research seed metrics")
    ensembles = []
    for row in csv_rows(analysis / "ensemble_metrics.csv"):
        values = {metric: number(row[metric]) for metric in ("macro_auroc", "die_ap", "macro_f1", "balanced_accuracy")}
        values["macro_ap"] = sum(number(row[f"ap_{label}"]) for label in ("peritoneum", "ovar", "tie")) / 3
        ensembles.append({"model": row["group"], "n_runs": int(row["n_runs"]), "metrics": values})
    if (len(ensembles) != len(GROUPS) or {r["model"] for r in ensembles} != set(GROUPS)
            or any(r["n_runs"] != sum(x["group"] == r["model"] for x in runs) for r in ensembles)):
        raise ValueError("Incomplete research ensemble metrics")

    return {"scope": "Research prototype; internal out-of-fold evaluation of annotated lesion crops.",
            "experiment_summary": {"version": "balanced_v1", "runs": 30, "folds": 150,
                                   "fold_epochs": manifest["total_epochs"], "crops": 560, "case_groups": 98,
                                   "die_crops": 51, "die_case_groups": 26, "reference": "A_gpu",
                                   "primary_metrics": ["macro_auroc", "die_ap"],
                                   "aggregation": "Mean and sample SD across training seeds; control seeds are averaged within training seed."},
            "model_comparison": model_comparison, "die_metrics": die_metrics,
            "seed_metrics": seed_metrics, "ensemble_results": ensembles,
            "bootstrap": {"cluster_unit": "case_group", "confidence_level": 0.95, "multiplicity_adjusted": False,
                          "comparisons": bootstrap},
            "scientific_limitations": [
                "The primary C versus A_gpu intervals include zero. The experiment does not establish biological specificity.",
                "Only the C versus Random Class DIE AP interval excludes zero; the intervals are unadjusted and exploratory across comparisons.",
                "Random Membership centered RMS is 0.374 to 0.509, versus 0.2243 for C and Random Class.",
                "The image and transcriptomic cohorts contain different patients. The profiles are class-level references.",
                "No independent cohort, patient-level molecular validation or clinical calibration is established.",
            ],
            "sources": ["balanced_v1/analysis/report.json", "balanced_v1/analysis/run_metrics.csv",
                        "balanced_v1/analysis/summary.csv", "balanced_v1/analysis/paired_bootstrap.csv",
                        "balanced_v1/analysis/seed_metrics.csv", "balanced_v1/analysis/ensemble_metrics.csv",
                        "balanced_v1_extended/training_seed_summary.csv", "docs/scientific_limitations.md"]}


@router.get("/api/research/results", summary="Get frozen out-of-fold research results",
            responses={200: {"description": "Experiment summary, six model summaries, DIE metrics and ten paired intervals"},
                       503: {"description": "Frozen research results unavailable"}})
def get_results():
    """Return seed summaries, DIE metrics, five paired comparisons and scientific limitations."""
    try:
        return research_results()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, detail={"code": "RESULTS_UNAVAILABLE", "message": "The verified research results are unavailable."}) from exc
