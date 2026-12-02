# Scientific results

The balanced study contains 30 ResNet18 runs, 150 held-out folds and 3,000 fold-epochs. It includes 560 annotated crops from 98 grouped cases. DIE accounts for 51 crops from 26 cases. The prespecified primary outcomes are macro AUROC and DIE average precision (AP). The extended analyses, including macro AP, paired error analysis, target geometry, plots and Grad-CAM, are post-hoc and exploratory. [Prespecified protocol](experiment_protocol.md)

## Out-of-fold performance

**Table 1. Crop-level out-of-fold performance, mean ± sample SD across training seeds**

| Variant | Runs | Macro AUROC | Macro AP | Macro F1 | Balanced accuracy | DIE AUROC | DIE AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_gpu | 3 | 0.9139 ± 0.0095 | 0.7402 ± 0.0167 | 0.6952 ± 0.0107 | 0.7433 ± 0.0048 | 0.8488 ± 0.0116 | 0.3580 ± 0.0242 |
| C | 3 | 0.9169 ± 0.0174 | 0.7453 ± 0.0319 | 0.7341 ± 0.0305 | 0.7855 ± 0.0361 | 0.8617 ± 0.0259 | 0.3826 ± 0.0568 |
| D1 | 3 | 0.9138 ± 0.0106 | 0.7389 ± 0.0160 | 0.7173 ± 0.0103 | 0.7700 ± 0.0128 | 0.8508 ± 0.0139 | 0.3669 ± 0.0320 |
| D2 | 3 | 0.9191 ± 0.0028 | 0.7467 ± 0.0137 | 0.7251 ± 0.0332 | 0.7796 ± 0.0373 | 0.8612 ± 0.0012 | 0.3771 ± 0.0232 |
| Random Class | 9 | 0.9152 ± 0.0115 | 0.7366 ± 0.0199 | 0.7132 ± 0.0103 | 0.7661 ± 0.0187 | 0.8555 ± 0.0139 | 0.3575 ± 0.0346 |
| Random Membership | 9 | 0.9165 ± 0.0084 | 0.7417 ± 0.0156 | 0.7127 ± 0.0193 | 0.7629 ± 0.0280 | 0.8590 ± 0.0095 | 0.3651 ± 0.0248 |

For the random controls, each training-seed value first averages the three control seeds. Macro AP equally weights the three class APs and is descriptive. C led on DIE AP, macro F1 and balanced accuracy. D2 led on macro AUROC and macro AP. Mean curve plots and probability-ensemble plots are provided separately. In the ensemble analysis, D2 led on macro AUROC (0.9313) and D1 led on DIE AP (0.4086). The random-control ensembles combine nine runs per variant, while the other ensembles combine three. [Seed summary](../experiments/results/balanced_v1_extended/training_seed_summary.csv) · [Separate ensemble results](../experiments/results/balanced_v1_extended/ensemble_metrics_separate.csv)

## Biological specificity

**Table 2. Prespecified paired comparison estimates and unadjusted 95% cluster bootstrap intervals**

| Comparison | Δ Macro AUROC [95% CI] | Δ DIE AP [95% CI] |
|---|---:|---:|
| C − A_gpu | +0.0030 [−0.0045, +0.0096] | +0.0247 [−0.0050, +0.0510] |
| C − D1 | +0.0031 [−0.0039, +0.0081] | +0.0157 [−0.0100, +0.0451] |
| C − D2 | −0.0022 [−0.0086, +0.0033] | +0.0056 [−0.0246, +0.0355] |
| C − Random Class | +0.0017 [−0.0039, +0.0072] | +0.0251 [+0.0016, +0.0511] |
| C − Random Membership | +0.0004 [−0.0040, +0.0048] | +0.0175 [−0.0099, +0.0457] |

The original paired bootstrap resampled 98 case clusters and retained all 1,000 draws. C exceeded A_gpu on both primary outcomes at training seeds 42 and 44, while both differences reversed at seed 43. The DIE AP contrast against Random Class was the only interval that excluded zero across the ten metric-by-comparator results. The intervals were unadjusted. The original comparison with A_gpu remained inconclusive on both primary outcomes.

Training-seed variability exceeded control-seed variability for both primary metrics within each random-control family. Across control-seed marginal means, the sample SDs for macro AUROC and DIE AP were 0.0004 and 0.0096 for Random Class, and 0.0021 and 0.0071 for Random Membership. The corresponding training-seed SDs are reported in Table 1. With three seeds per axis, these marginal SDs are descriptive. [Control-seed results](../experiments/results/balanced_v1_extended/control_seed_means.csv)

The permutation controls preserve the geometry of the target set under relabeling, and D2 achieved the highest mean macro AUROC. Random Class matches centered target RMS, while Random Membership changes it. The overall pattern supports follow-up on DIE ranking. It does not isolate a performance effect attributable to the correct biological mapping. [Bootstrap data](../experiments/runs/balanced_v1/analysis/paired_bootstrap.csv) · [Extended target geometry](extended_analysis.md)
