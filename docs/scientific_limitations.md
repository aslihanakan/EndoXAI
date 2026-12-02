# Scientific limitations

## Cohort and biological interpretation

- The GLENDA image cohort and GSE141549 transcriptomic cohort represent different people. The experiment links lesion classes through a prespecified mapping, including `tie` to `deep`. This mapping is a research assumption. Fixed auxiliary targets provide class-level supervision and cannot support patient-specific pathway measurements.
- Each class receives a single five-dimensional vector. The design cannot quantify within-class biological heterogeneity or verify that learned image features correspond to the individual genes, pathways or mechanisms represented by the target coordinates.
- The prescribed controls challenge biological specificity under different target constructions. Derangements preserve pairwise geometry under relabeling. Random Class matches centered RMS but changes geometry. Random Membership changes both geometry and scale, which limits attribution to membership alone. A higher target RMS can alter the scale of regression residuals and gradients at a fixed loss weight. The available analysis does not quantify that gradient effect. [Target analysis](extended_analysis.md)

## Statistical interpretation

- The 560 annotated crops come from 98 cases, including 26 cases with DIE crops. Case-cluster bootstrap retains within-case dependence while the prespecified AUROC and AP remain crop-level metrics. Crops, seeds and repeated appearances of the same case are correlated observations.
- Three training seeds and three sampled control seeds characterize variability within this design. Seed-specific differences reverse for C versus A_gpu. The single unadjusted interval excluding zero among ten reported metric-by-comparator results is exploratory. Intervals containing zero do not establish equivalence. [Prespecified comparisons](scientific_results.md)
- The exploratory case analysis aggregates known crops from a case. Maximum scores and any-positive decisions depend on crop availability and can favor cases with more crops. These case results do not measure performance of a prospective patient-level detection workflow.
- The exploratory probability ensembles use different counts of component runs across variants. Their curves and metrics have their own outputs. The seed-average results remain the primary summaries.
- An independent cohort, clinical thresholds, probability calibration and prospective validation remain open. The study provides grouped internal out-of-fold evaluation of annotated lesion crops.

## Explanation scope

Comparative Grad-CAM uses the same DIE logit for both held-out fold models and shows spatial sensitivity of that score in selected lesion crops. Map colors are scaled within each image-model panel. Spatial agreement with annotation masks, explanation faithfulness and quantitative localization have not been validated. The overlays cannot support claims about molecular activity, causal image mechanisms or lesion localization accuracy. [Grad-CAM method](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
