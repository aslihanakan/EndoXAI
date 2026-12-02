"""Read validated OOF results and generate exploratory tables and figures without training."""

import argparse
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from PIL import Image
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             precision_recall_fscore_support, roc_curve)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "src"))

import evaluate
from controls import PERMS
from dataset import crop_path, tf_eval
from run_manifest import DEFAULT_MANIFEST, resolve_outdir
from targets import load_targets
from train_cv import run_signature, run_tag

RUNS = ROOT / "experiments" / "runs" / "balanced_v1"
OUTPUT = ROOT / "experiments" / "results" / "balanced_v1_extended"
GROUPS = evaluate.GROUPS
NAMES = dict(zip(GROUPS, ("A_gpu", "C", "D1", "D2", "Random Class", "Random Membership")))
CLASSES = ("Peritoneal", "Ovarian", "DIE")
COLORS = dict(zip(GROUPS, ("#545B66", "#A9372C", "#007589", "#4A6EB4", "#81538D", "#257B54")))
DASHES = dict(zip(GROUPS, ("--", "-", ":", "-.", "--", "-")))
OUTCOMES = ("A wrong / C right", "A right / C wrong", "Both right", "Both wrong")
METRICS = {"macro_auroc": "Macro AUROC", "macro_ap": "Macro AP", "macro_f1": "Macro F1",
           "balanced_accuracy": "Balanced accuracy", "die_ap": "DIE AP", "die_precision": "DIE precision",
           "die_recall": "DIE recall", "die_f1": "DIE F1", "auroc_tie": "DIE AUROC"}


def setup_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelcolor": "#28313B", "text.color": "#202A33", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.alpha": 0.24, "legend.frameon": False, "pdf.fonttype": 42,
                         "figure.titlesize": 14, "figure.titleweight": "bold"})


def export(fig, out, name):
    for extension in ("png", "pdf"):
        fig.savefig(out / f"{name}.{extension}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def metrics(df):
    base = evaluate.metrics(df)
    p, r, f, _ = precision_recall_fscore_support(df.y, df[evaluate.PC].to_numpy().argmax(1),
                                                 labels=[2], zero_division=0)
    return dict(base, macro_ap=np.mean([base[f"ap_{s}"] for s in evaluate.SIN]),
                die_precision=p[0], die_recall=r[0], die_f1=f[0])


def write_performance(verified, by_group, out):
    rows = [dict(exp_id=r["exp_id"], variant=NAMES[r["group"]], group=r["group"],
                 training_seed=r["training_seed"], control_seed=r["control_seed"], **metrics(df)) for r, df in verified]
    scores = pd.DataFrame(rows)
    scores.to_csv(out / "run_metrics_exploratory.csv", index=False)
    means = scores.groupby(["group", "training_seed"], sort=False)[list(METRICS)].mean().reset_index()
    summaries = means.groupby("group", sort=False)[list(METRICS)].agg(["mean", "std"])
    summaries.columns = [f"{metric}_{stat}" for metric, stat in summaries.columns]
    summaries.to_csv(out / "training_seed_summary.csv")
    controls = scores.dropna(subset=["control_seed"]).groupby(["group", "control_seed"])[list(METRICS)].mean()
    controls.to_csv(out / "control_seed_means.csv")
    ensemble, ensemble_scores = {}, []
    for group, frames in by_group.items():
        frame = frames[0].copy()
        frame[evaluate.PC] = np.mean([df[evaluate.PC].to_numpy() for df in frames], axis=0)
        ensemble[group] = frame
        ensemble_scores.append(dict(variant=NAMES[group], n_runs=len(frames), **metrics(frame)))
    pd.DataFrame(ensemble_scores).to_csv(out / "ensemble_metrics_separate.csv", index=False)
    return means, summaries, ensemble


def performance_figures(means, summary, out):
    figures = [("model_performance", "Out-of-fold model performance",
                ("macro_auroc", "macro_ap", "macro_f1", "balanced_accuracy")),
               ("die_performance", "DIE crop-level performance",
                ("die_ap", "die_precision", "die_recall", "die_f1"))]
    for filename, title, fields in figures:
        fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.7), layout="constrained")
        fig.suptitle(title + "\nMean ± SD across three training seeds")
        for ax, key in zip(axes.flat, fields):
            for idx, group in enumerate(GROUPS):
                row = summary.loc[group]
                ax.errorbar(row[f"{key}_mean"], idx, xerr=row[f"{key}_std"], fmt="o", capsize=3,
                            color=COLORS[group])
            ax.set(yticks=range(len(GROUPS)), yticklabels=[NAMES[g] for g in GROUPS], xlabel=METRICS[key])
            ax.invert_yaxis()
        export(fig, out, filename)

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), layout="constrained")
    fig.suptitle("Training-seed variability")
    for ax, key in zip(axes, ("macro_auroc", "die_ap")):
        for group, part in means.groupby("group", sort=False):
            ax.plot(part.training_seed, part[key], DASHES[group], marker="o", color=COLORS[group], label=NAMES[group])
        ax.set(xticks=[42, 43, 44], xlabel="Training seed", ylabel=METRICS[key])
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    export(fig, out, "training_seed_variability")


def curve_figures(by_group, ensemble, out):
    grid = np.linspace(0, 1, 301)
    for label, groups in (("seed_mean", by_group), ("ensemble", {g: [f] for g, f in ensemble.items()})):
        for kind in ("roc", "precision_recall"):
            fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.75), layout="constrained", sharex=True, sharey=True)
            fig.get_layout_engine().set(wspace=.11)
            title = "ROC" if kind == "roc" else "Precision-recall"
            mode = "Mean curves across runs" if label == "seed_mean" else "Probability ensembles"
            fig.suptitle(f"{title} curves by class | {mode}")
            for idx, ax in enumerate(axes):
                for group, frames in groups.items():
                    curves = []
                    for df in frames:
                        true = df.y.to_numpy() == idx
                        probability = df[evaluate.PC[idx]].to_numpy()
                        if kind == "roc":
                            x, y, _ = roc_curve(true, probability, drop_intermediate=False)
                            curves.append(np.interp(grid, x, y))
                        else:
                            y, x, _ = precision_recall_curve(true, probability)
                            ascending = x[::-1]
                            ix = np.searchsorted(ascending, grid, side="left").clip(max=len(x) - 1)
                            curves.append(y[::-1][ix])
                    ax.plot(grid, np.mean(curves, axis=0), DASHES[group], lw=1.45, color=COLORS[group], label=NAMES[group])
                if kind == "roc":
                    ax.plot([0, 1], [0, 1], "-", color="#9A9EA4", lw=0.8)
                    ax.set(xlabel="False positive rate", ylabel="True positive rate" if idx == 0 else "")
                else:
                    ax.axhline((frames[0].y == idx).mean(), color="#9A9EA4", lw=0.8)
                    ax.set(xlabel="Recall", ylabel="Precision" if idx == 0 else "")
                ax.set(title=CLASSES[idx], xlim=(0, 1), ylim=(0, 1.02), xticks=np.linspace(0, 1, 5))
                ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            axes[-1].legend(loc="lower left", bbox_to_anchor=(1, 0))
            export(fig, out, f"{kind}_{label}")


def confusion_figure(by_group, out):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.8), layout="constrained")
    fig.suptitle("Out-of-fold confusion matrices\nMean row-normalized proportions across runs")
    records = []
    for ax, (group, frames) in zip(axes.flat, by_group.items()):
        values = np.mean([confusion_matrix(df.y, df[evaluate.PC].to_numpy().argmax(1), labels=[0, 1, 2],
                                          normalize="true") for df in frames], axis=0)
        image = ax.imshow(values, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        ax.set(title=NAMES[group], xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel="Predicted class", ylabel="True class")
        for i, j in np.ndindex((3, 3)):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color="white" if values[i, j] > 0.58 else "#182530")
            records.append(dict(variant=NAMES[group], true_class=CLASSES[i], predicted_class=CLASSES[j], proportion=values[i, j]))
    fig.colorbar(image, ax=axes, shrink=0.78, label="Proportion within true class")
    pd.DataFrame(records).to_csv(out / "confusion_matrices_seed_mean.csv", index=False)
    export(fig, out, "confusion_matrices")


def forest_plot(source, out):
    data = pd.read_csv(source / "analysis" / "paired_bootstrap.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained", sharey=True)
    fig.suptitle("Prespecified paired comparisons | Case-cluster bootstrap")
    for ax, metric in zip(axes, ("macro_auroc", "die_ap")):
        block = data[data.metric == metric]
        labels = [f"C - {NAMES[name.split(' - ')[1]]}" for name in block.comparison]
        ax.axvline(0, color="#646C78", ls="--", lw=1)
        for idx, row in enumerate(block.itertuples()):
            color = COLORS["C"] if row.ci95_low > 0 or row.ci95_high < 0 else "#336585"
            ax.hlines(idx, row.ci95_low, row.ci95_high, lw=1.8, color=color)
            ax.plot(row.estimate, idx, marker="o", color=color)
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel=f"Δ {METRICS[metric]} (unadjusted 95% CI)")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.3f}" if metric == "macro_auroc" else "{x:.2f}"))
    axes[0].invert_yaxis()
    export(fig, out, "bootstrap_forest")


def geometry(out):
    proposed, _ = load_targets()
    matrices = [("C", proposed), ("D1", proposed[list(PERMS[0])]), ("D2", proposed[list(PERMS[1])])]
    for group in ("D_random_class", "D_random_membership"):
        for seed in (11, 22, 33):
            targets, _ = load_targets(variant=group, control_seed=seed)
            abbreviation = "RC" if group == "D_random_class" else "RM"
            matrices.append((f"{abbreviation} {seed}", targets))
    names = [name for name, _ in matrices]
    pairs = list(combinations(range(3), 2))
    summary, pair_rows = [], []
    for name, arr in matrices:
        raw = arr.astype(float)
        centered = raw - raw.mean(0)
        singular = np.linalg.svd(centered, compute_uv=False)
        distances = []
        for i, j in pairs:
            distance = np.linalg.norm(raw[i] - raw[j])
            distances.append(distance)
            cosine = float(np.dot(raw[i], raw[j]) / (np.linalg.norm(raw[i]) * np.linalg.norm(raw[j])))
            pair_rows.append(dict(target_set=name, class_1=CLASSES[i], class_2=CLASSES[j],
                                  euclidean_distance=distance, cosine_similarity=cosine))
        summary.append(dict(target_set=name, raw_rms=np.sqrt(np.mean(raw**2)), centered_rms=np.sqrt(np.mean(centered**2)),
                            min_distance=min(distances), max_distance=max(distances), mean_distance=np.mean(distances),
                            centered_rank=np.linalg.matrix_rank(centered), singular_ratio=singular[1] / singular[0]))
    table = pd.DataFrame(summary)
    pair_table = pd.DataFrame(pair_rows)
    table.to_csv(out / "pathway_geometry_summary.csv", index=False)
    pair_table.to_csv(out / "pathway_pairwise_geometry.csv", index=False)
    for name in ("D1", "D2"):
        subset = pair_table[pair_table.target_set == name]
        baseline = pair_table[pair_table.target_set == "C"]
        for col in ("euclidean_distance", "cosine_similarity"):
            np.testing.assert_allclose(sorted(subset[col]), sorted(baseline[col]), atol=1e-12)

    fig, axes = plt.subplots(3, 3, figsize=(10.2, 7.6), layout="constrained")
    fig.suptitle("Auxiliary target matrices | Raw JSON scale")
    limit = max(float(np.abs(arr).max()) for _, arr in matrices)
    for ax, (name, arr) in zip(axes.flat, matrices):
        image = ax.imshow(arr, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
        ax.grid(False)
        prefix = "R" if name.startswith("RC") else "P"
        ax.set(title=name, xticks=np.arange(5), xticklabels=[f"{prefix}{i}" for i in range(1, 6)],
               yticks=np.arange(3), yticklabels=CLASSES)
        for i, j in np.ndindex(arr.shape):
            color = "white" if abs(arr[i, j]) > 0.65 * limit else "#202A33"
            ax.text(j, i, f"{arr[i,j]:.2f}", ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(image, ax=axes, shrink=0.80, label="Target value")
    export(fig, out, "pathway_target_heatmap")

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), layout="constrained", sharey=True)
    fig.suptitle("Pathway target geometry | Post-hoc descriptive analysis")
    x = np.arange(len(names))
    for idx, ((i, j), marker) in enumerate(zip(pairs, ("o", "s", "^"))):
        pair = pair_table[(pair_table.class_1 == CLASSES[i]) & (pair_table.class_2 == CLASSES[j])]
        for ax, col in zip(axes, ("euclidean_distance", "cosine_similarity")):
            ax.scatter(pair[col], x + (idx - 1) * .18, label=f"{CLASSES[i]} / {CLASSES[j]}", marker=marker, s=26)
    axes[2].scatter(table.centered_rms, x, color="#663C8B", marker="D", s=25)
    for ax, title in zip(axes, ("Euclidean distance", "Raw cosine similarity", "Centered RMS")):
        ax.set(xlabel=title, yticks=x, yticklabels=names)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8)
    axes[0].invert_yaxis()
    export(fig, out, "pathway_geometry_comparison")
    return table


def outcome(a, c):
    return np.select([~a & c, a & ~c, a & c], OUTCOMES[:3], default=OUTCOMES[3])


def binary_metrics(truth, prediction, score):
    precision, recall, f1, _ = precision_recall_fscore_support(truth, prediction, average="binary", zero_division=0)
    return dict(precision=precision, recall=recall, f1=f1, ap=average_precision_score(truth, score))


def die_errors(verified, out):
    paired = {(r["group"], r["training_seed"]): df for r, df in verified if r["group"] in ("A_gpu", "C")}
    crop_rows, case_rows, metrics_rows, counts = [], [], [], []
    for seed in (42, 43, 44):
        first, second = (paired[group, seed] for group in ("A_gpu", "C"))
        crop = first[["yol", "case_id", "group", "fold", "y"]].copy()
        crop["training_seed"] = seed
        crop["true_class"] = np.take(CLASSES, crop.y)
        crop["true_die"] = crop.y.eq(2)
        for tag, frame in (("a_gpu", first), ("c", second)):
            prediction = frame[evaluate.PC].to_numpy().argmax(1)
            crop[f"{tag}_predicted_class"] = np.take(CLASSES, prediction)
            crop[f"{tag}_correct"] = prediction == crop.y
            crop[f"{tag}_predicted_die"] = prediction == 2
            crop[f"{tag}_die_score"] = frame.p_tie
        crop["outcome"] = outcome(crop.a_gpu_correct, crop.c_correct)
        crop_rows.append(crop.drop(columns="y"))
        case = (crop.groupby(["case_id", "group", "fold"], as_index=False)
                .agg(n_crops=("yol", "size"), true_die=("true_die", "any"),
                     a_gpu_predicted_die=("a_gpu_predicted_die", "any"), c_predicted_die=("c_predicted_die", "any"),
                     a_gpu_die_score=("a_gpu_die_score", "max"), c_die_score=("c_die_score", "max")))
        case["training_seed"] = seed
        case["outcome"] = outcome(case.a_gpu_predicted_die.eq(case.true_die), case.c_predicted_die.eq(case.true_die))
        case_rows.append(case)
        for unit, frame in (("crop", crop), ("case", case)):
            for tag, name in (("a_gpu", "A_gpu"), ("c", "C")):
                row = binary_metrics(frame.true_die, frame[f"{tag}_predicted_die"], frame[f"{tag}_die_score"])
                metrics_rows.append(dict(unit=unit, training_seed=seed, variant=name, n=len(frame),
                                         n_die=int(frame.true_die.sum()), **row))
            for subset, rows in (("All", frame), ("True DIE", frame[frame.true_die]), ("True non-DIE", frame[~frame.true_die])):
                for label in OUTCOMES:
                    selected = rows[rows.outcome == label]
                    counts.append(dict(unit=unit, subset=subset, training_seed=seed, outcome=label,
                                       n=len(selected), distinct_cases=selected.case_id.nunique()))
    crops = pd.concat(crop_rows, ignore_index=True)
    cases = pd.concat(case_rows, ignore_index=True)
    crops.to_csv(out / "paired_crop_outcomes.csv", index=False)
    cases.to_csv(out / "paired_case_outcomes.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(out / "die_unit_metrics.csv", index=False)
    pd.DataFrame(counts).to_csv(out / "paired_error_counts.csv", index=False)
    return crops


def select_cam_examples(crops):
    candidates = crops[crops.true_die].copy()
    candidates["selection_hash"] = candidates.yol.map(
        lambda path: hashlib.sha256(f"endoxai-gradcam-v1|{path}".encode()).hexdigest())
    chosen = []
    used_cases = set()
    for label in OUTCOMES:
        n_selected = 0
        eligible = candidates[candidates.outcome == label].sort_values(["training_seed", "selection_hash", "yol"])
        for row in eligible.itertuples(index=False):
            if row.case_id in used_cases:
                continue
            chosen.append(row._asdict())
            used_cases.add(row.case_id)
            n_selected += 1
            if n_selected == 2:
                break
    selection = pd.DataFrame(chosen)
    selection.insert(0, "example", [f"E{i:02d}" for i in range(1, len(selection) + 1)])
    return selection


def comparative_gradcam(crops, verified, source, out):
    import torch
    import torch.nn.functional as F
    import model_aux

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    selection = select_cam_examples(crops)
    if selection.empty:
        raise ValueError("No eligible held-out DIE observations for Grad-CAM")
    models = {}
    runs = {(r["group"], r["training_seed"]): r for r, _ in verified if r["group"] in ("A_gpu", "C")}
    for seed, fold in selection[["training_seed", "fold"]].drop_duplicates().itertuples(index=False, name=None):
        for group in ("A_gpu", "C"):
            run = runs[group, seed]
            sig = run_signature(run["variant"], seed, None, None, run["lambda_aux"], run["epochs"], 0.0001, False, True)
            _, tag = run_tag(sig)
            folder = resolve_outdir(run, str(source))
            with patch.object(model_aux, "PRETRAINED_WEIGHTS", None):
                model = model_aux.AuxResNet18().eval()
            weights = folder / f"cv_kirpma_{tag}_s{seed}_fold{fold}.pt"
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True, mmap=True))
            model.requires_grad_(False)
            models[group, seed, fold] = model, weights.name

    fig, axes = plt.subplots(4, 6, figsize=(13.2, 9.5), layout="constrained")
    fig.suptitle("Held-out DIE crops | Comparative Grad-CAM\nFixed target: DIE class logit | Matched seed and fold within each pair")
    for ax in axes.flat:
        ax.set_axis_off()
    differences = []
    positions = dict.fromkeys(OUTCOMES, 0)
    for idx, row in enumerate(selection.itertuples(index=False)):
        start = 3 * positions[row.outcome]
        panel = axes[OUTCOMES.index(row.outcome), start:start + 3]
        positions[row.outcome] += 1
        with Image.open(crop_path(row.yol)) as image:
            tensor = tf_eval(image.convert("RGB"))
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        rgb = (tensor * std + mean).permute(1, 2, 0).numpy().clip(0, 1)
        panel[0].imshow(rgb)
        panel[0].set_title(f"{row.example} | Seed {row.training_seed} | Fold {row.fold}\n{row.outcome}", fontsize=9)
        for j, (group, tag) in enumerate((("A_gpu", "a_gpu"), ("C", "c")), 1):
            model, weight_name = models[group, row.training_seed, row.fold]
            activation = []
            hook = model.backbone.layer4.register_forward_hook(lambda _m, _i, value: activation.append(value))
            try:
                logits, _ = model(tensor.unsqueeze(0).clone().requires_grad_(True))
                probs = logits.detach().softmax(1)[0]
                target = logits[0, 2]
                grad, = torch.autograd.grad(target, activation[0])
                cam = (grad.mean((2, 3), keepdim=True) * activation[0]).sum(1, keepdim=True).relu()
                cam = F.interpolate(cam, rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
            finally:
                hook.remove()
            scale = float(cam.max())
            if scale > 0:
                cam = cam / scale
            recorded = float(getattr(row, f"{tag}_die_score"))
            difference = abs(float(probs[2]) - recorded)
            predicted = CLASSES[int(probs.argmax())]
            expected = getattr(row, f"{tag}_predicted_class")
            if predicted != expected or difference > 5e-4 or not np.isfinite(cam).all():
                raise ValueError(f"CPU inference disagrees with held-out OOF entry: {row.example}, {group}, {difference}")
            differences.append(difference)
            selection.loc[idx, f"{tag}_checkpoint"] = weight_name
            selection.loc[idx, f"{tag}_die_score_cpu"] = float(probs[2])
            selection.loc[idx, f"{tag}_gradcam_max_raw"] = scale
            ax = panel[j]
            ax.imshow(rgb)
            ax.imshow(cam, cmap="magma", vmin=0, vmax=1, alpha=cam * .65)
            ax.set_title(f"{group} | {expected}\nDIE score {recorded:.3f}", fontsize=9)
    selection.to_csv(out / "gradcam_selection.csv", index=False)
    export(fig, out, "comparative_gradcam")
    return dict(n_examples=len(selection), n_distinct_cases=int(selection.case_id.nunique()),
                by_outcome=selection.outcome.value_counts().to_dict(), max_absolute_die_score_difference=max(differences),
                quantitative_localization_validated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.outdir.resolve()
    if not out.is_relative_to(OUTPUT.parent.resolve()) or out == OUTPUT.parent.resolve():
        parser.error("Output must be a dedicated directory below experiments/results")
    setup_style()
    verified = evaluate.load_balanced_results(DEFAULT_MANIFEST, str(RUNS))
    by_group = {group: [df for run, df in verified if run["group"] == group] for group in GROUPS}
    out.mkdir(parents=True, exist_ok=True)
    means, summary, ensemble = write_performance(verified, by_group, out)
    performance_figures(means, summary, out)
    curve_figures(by_group, ensemble, out)
    confusion_figure(by_group, out)
    forest_plot(RUNS, out)
    geometry(out)
    crops = die_errors(verified, out)
    cam = comparative_gradcam(crops, verified, RUNS, out)
    report = {"analysis_status": "post-hoc exploratory, except reproduced prespecified results",
              "n_runs": len(verified), "n_folds": sum(len(r["folds"]) for r, _ in verified),
              "gradcam": cam, "oof_alignment_validated": True}
    (out / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
