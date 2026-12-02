# Extended exploratory analysis

This post-hoc analysis uses frozen `balanced_v1` outcomes and existing checkpoints. The prespecified endpoints and their original paired bootstrap are reproduced for context. All new figures, the target geometry, macro AP, case-level aggregation and example selection are exploratory. The [analysis script](../experiments/analysis/balanced_v1_extended.py) reads the 30 manifest-aligned OOF runs and writes only to a dedicated results directory.

To regenerate the outputs, run `python -B experiments/analysis/balanced_v1_extended.py` from the project root with the training dependencies and Matplotlib installed. The script loads weights for inference and activation gradients, with the models in evaluation mode.

## Pathway target geometry

Rows are the Peritoneal, Ovarian and DIE class targets. Euclidean distances use the raw JSON coordinates. Cosine similarities use the uncentered row vectors. Target scale is also summarized as raw RMS and as RMS after subtracting each coordinate's mean across classes. The ratio of the second to the first singular value of the centered matrix describes the balance of its two nonzero axes. This describes the target triangle and does not measure separability of image features.

**Table 1. Auxiliary target geometry by target set**

| Target set | Centered RMS | Minimum distance | Maximum distance | Mean distance | Singular value ratio |
|---|---:|---:|---:|---:|---:|
| C | 0.2243 | 0.6078 | 1.0772 | 0.8475 | 0.4957 |
| D1 | 0.2243 | 0.6078 | 1.0772 | 0.8475 | 0.4957 |
| D2 | 0.2243 | 0.6078 | 1.0772 | 0.8475 | 0.4957 |
| Random Class 11 | 0.2243 | 0.5975 | 1.0321 | 0.8492 | 0.5358 |
| Random Class 22 | 0.2243 | 0.5022 | 1.0826 | 0.8339 | 0.4097 |
| Random Class 33 | 0.2243 | 0.6162 | 1.1476 | 0.8392 | 0.3709 |
| Random Membership 11 | 0.3742 | 1.2159 | 1.7715 | 1.4283 | 0.5793 |
| Random Membership 22 | 0.5086 | 1.5250 | 2.4824 | 1.9274 | 0.4991 |
| Random Membership 33 | 0.4289 | 1.4068 | 1.8354 | 1.6514 | 0.7360 |

All nine sets have centered rank two and distinct class targets. Raw and centered RMS agree to displayed precision. For C, the Peritoneal–Ovarian, Peritoneal–DIE and Ovarian–DIE distances are 0.8574, 0.6078 and 1.0772. The respective raw cosine similarities are −0.5664, +0.0156 and −0.8329. D1 and D2 permute both pairwise matrices by the same row and column permutation, so they preserve the distance multiset, cosine multiset and singular spectrum. They change which lesion pair corresponds to each edge. D1 assigns the shortest edge to Ovarian–DIE and D2 assigns it to Peritoneal–Ovarian.

Random Class matches centered RMS while producing different distances and angles. Random Membership has about 1.67–2.27 times C's centered RMS and larger Euclidean separation across all pairs. The larger target scale can affect MSE and the gradients used by the auxiliary branch at fixed λ. These offline summaries do not infer actual training gradients or isolate a membership effect. [Geometry summary](../experiments/results/balanced_v1_extended/pathway_geometry_summary.csv) · [Pairwise distances and cosines](../experiments/results/balanced_v1_extended/pathway_pairwise_geometry.csv)

In the heatmap, P1 through P5 follow the JSON order. They denote Extracellular matrix organization, Cell Cycle, Mitotic, COPI-dependent Golgi-to-ER retrograde traffic, Signaling by GPCR, and Biological oxidations. Random Class uses generic R1 through R5 coordinates. Random Membership coordinates retain their pathway slots with randomized gene membership. [Target contract](../data/pathway/cnn_pathway_targets.json)

## Paired DIE error analysis

Each crop is paired by its frozen image identifier, case, fold and training seed. The crop decision is the three-class argmax. The DIE metric treats argmax DIE as positive and ranks all crops by the DIE score for AP. The case analysis is separately defined. A case is positive when any of its annotated crops has a DIE label. The case is predicted positive when any constituent crop is classified as DIE, and case AP uses the maximum DIE score across those crops. No threshold is fitted. The case analysis uses known annotated crops and is sensitive to the number of crops in each case.

**Table 2. Paired DIE precision, recall, F1 and AP, mean across three training seeds**

| Unit | Variant | Samples per seed | DIE positives per seed | Precision | Recall | F1 | AP |
|---|---|---:|---:|---:|---:|---:|---:|
| Crop | A_gpu | 560 | 51 | 0.3240 | 0.5359 | 0.4036 | 0.3580 |
| Crop | C | 560 | 51 | 0.3846 | 0.6471 | 0.4809 | 0.3826 |
| Case | A_gpu | 98 | 26 | 0.4386 | 0.8205 | 0.5714 | 0.4946 |
| Case | C | 98 | 26 | 0.4624 | 0.8333 | 0.5939 | 0.4987 |

**Table 3. Paired directional errors by training seed**

| Unit and subset | Training seed | A wrong / C right | A right / C wrong | Both right | Both wrong |
|---|---:|---:|---:|---:|---:|
| Crop, all classes | 42 | 26 | 12 | 451 | 71 |
| Crop, all classes | 43 | 15 | 16 | 449 | 80 |
| Crop, all classes | 44 | 24 | 6 | 465 | 65 |
| Crop, true DIE | 42 | 12 | 0 | 25 | 14 |
| Crop, true DIE | 43 | 2 | 2 | 28 | 19 |
| Crop, true DIE | 44 | 5 | 0 | 27 | 19 |
| Case, binary DIE | 42 | 3 | 4 | 63 | 28 |
| Case, binary DIE | 43 | 6 | 3 | 62 | 27 |
| Case, binary DIE | 44 | 6 | 1 | 65 | 26 |

Among true-DIE crops, the 19 C-only correct and two A-only correct entries are crop-by-seed observations. A crop or case can appear across seeds. At case level, C's mean AP advantage is about 0.0040 and seed 42 favors A_gpu by about 0.0138. This difference in direction between levels supports keeping the units separate. [Crop records](../experiments/results/balanced_v1_extended/paired_crop_outcomes.csv) · [Case records](../experiments/results/balanced_v1_extended/paired_case_outcomes.csv) · [Metrics by seed and unit](../experiments/results/balanced_v1_extended/die_unit_metrics.csv) · [Directional error counts](../experiments/results/balanced_v1_extended/paired_error_counts.csv)

## Comparative Grad-CAM selection

The candidate pool contains all true-DIE crop-by-seed observations. The fixed stratum order is C-only correct, A_gpu-only correct, both correct, then both wrong. Within a stratum, candidates are ordered by ascending training seed and lexicographic SHA-256 of `endoxai-gradcam-v1|<relative crop path>`. The crop path breaks ties. The first two eligible crops from distinct cases are used per stratum, and a case is used at most once across the figure. No probabilities, lesion appearance or observed heatmaps enter the ordering. Seed 42 has zero A_gpu-only correct true-DIE crops, so the reverse-disagreement examples use seed 43.

Each pair uses the same crop and preprocessing, the matching held-out fold checkpoint for both variants, and Grad-CAM of the fixed DIE logit at the last ResNet block. The prediction and recorded DIE score are checked against OOF before rendering. Each panel scales positive activation to its own maximum, so visual intensity is relative within the panel. The overlays show qualitative class-score sensitivity. Quantitative localization validation was not performed. [Deterministic example and checkpoint ledger](../experiments/results/balanced_v1_extended/gradcam_selection.csv) · [Validation record](../experiments/results/balanced_v1_extended/validation.json) · [Grad-CAM primary method](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)

The figure contains eight distinct cases with two examples per stratum. All 16 local checkpoint predictions agreed with the recorded OOF class. The largest absolute difference in DIE score was 0.00000346.

## Figure index

| Figure | PNG | PDF |
|---|---|---|
| Model performance | [PNG](../experiments/results/balanced_v1_extended/model_performance.png) | [PDF](../experiments/results/balanced_v1_extended/model_performance.pdf) |
| ROC curves, seed averages | [PNG](../experiments/results/balanced_v1_extended/roc_seed_mean.png) | [PDF](../experiments/results/balanced_v1_extended/roc_seed_mean.pdf) |
| ROC curves, probability ensembles | [PNG](../experiments/results/balanced_v1_extended/roc_ensemble.png) | [PDF](../experiments/results/balanced_v1_extended/roc_ensemble.pdf) |
| Precision-recall curves, seed averages | [PNG](../experiments/results/balanced_v1_extended/precision_recall_seed_mean.png) | [PDF](../experiments/results/balanced_v1_extended/precision_recall_seed_mean.pdf) |
| Precision-recall curves, probability ensembles | [PNG](../experiments/results/balanced_v1_extended/precision_recall_ensemble.png) | [PDF](../experiments/results/balanced_v1_extended/precision_recall_ensemble.pdf) |
| Confusion matrices | [PNG](../experiments/results/balanced_v1_extended/confusion_matrices.png) | [PDF](../experiments/results/balanced_v1_extended/confusion_matrices.pdf) |
| Bootstrap forest plot | [PNG](../experiments/results/balanced_v1_extended/bootstrap_forest.png) | [PDF](../experiments/results/balanced_v1_extended/bootstrap_forest.pdf) |
| Training seed variability | [PNG](../experiments/results/balanced_v1_extended/training_seed_variability.png) | [PDF](../experiments/results/balanced_v1_extended/training_seed_variability.pdf) |
| DIE performance | [PNG](../experiments/results/balanced_v1_extended/die_performance.png) | [PDF](../experiments/results/balanced_v1_extended/die_performance.pdf) |
| Pathway target heatmap | [PNG](../experiments/results/balanced_v1_extended/pathway_target_heatmap.png) | [PDF](../experiments/results/balanced_v1_extended/pathway_target_heatmap.pdf) |
| Pathway geometry | [PNG](../experiments/results/balanced_v1_extended/pathway_geometry_comparison.png) | [PDF](../experiments/results/balanced_v1_extended/pathway_geometry_comparison.pdf) |
| Comparative Grad-CAM | [PNG](../experiments/results/balanced_v1_extended/comparative_gradcam.png) | [PDF](../experiments/results/balanced_v1_extended/comparative_gradcam.pdf) |

ROC and precision-recall traces are one-vs-rest per class. Seed-average figures average curves on common grids, with equal weighting of the three control seeds within each training seed. Reported AP comes from the individual OOF scores. The displayed mean precision-recall traces are descriptive. Confusion matrices average proportions normalized within each true class. [Per-run metrics](../experiments/results/balanced_v1_extended/run_metrics_exploratory.csv) · [Training-seed summary](../experiments/results/balanced_v1_extended/training_seed_summary.csv) · [Control seed means](../experiments/results/balanced_v1_extended/control_seed_means.csv)
