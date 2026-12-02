"""Makine tarafından doğrulanan nihai deney protokolü."""

BACKBONE = "ResNet18"
OPTIMIZER = "AdamW"
SCHEDULER = "CosineAnnealingLR"
WEIGHT_DECAY = 0.01
DEFAULT_LR = 0.0001
TRAIN_BATCH_SIZE = 16
TEST_BATCH_SIZE = 32
FOLDS = (0, 1, 2, 3, 4)
EPOCHS = 20
TRAIN_SEEDS = (42, 43, 44)
CONTROL_SEEDS = (11, 22, 33)
AUX_LAMBDA = 0.1
BASELINE_LAMBDA = 0.0
PLAN_NAME = "EndoXAI_Final_Balanced_Plan"
BALANCED_ROOT = "experiments/runs/balanced_v1"

FIXED_HYPERPARAMETERS = {
    "backbone": f"{BACKBONE} (ImageNet)",
    "cv_folds": list(FOLDS),
    "epochs": EPOCHS,
    "lambda_aux_default": AUX_LAMBDA,
    "lambda_aux_model_A": BASELINE_LAMBDA,
    "lr": DEFAULT_LR,
    "optimizer": f"{OPTIMIZER} (weight_decay={WEIGHT_DECAY})",
    "scheduler": SCHEDULER,
    "train_batch_size": TRAIN_BATCH_SIZE,
    "test_batch_size": TEST_BATCH_SIZE,
    "target_scaling": "raw_direct_json (legacy_scale=False)",
    "hardware": "Google Colab GPU",
}


def balanced_runs():
    primary_target = "data/pathway/cnn_pathway_targets.json"
    groups = [
        ("A_gpu", "A_gpu", "A", None, None, "A_gpu", "none"),
        ("C", "C", "C", None, None, "C_lam0.1", primary_target),
        ("D1", "D1", "D_perm", None, 0, "Dperm0_lam0.1", f"{primary_target} (perm_id=0)"),
        ("D2", "D2", "D_perm", None, 1, "Dperm1_lam0.1", f"{primary_target} (perm_id=1)"),
    ]
    for variant, label, filename in (
        ("D_random_class", "DRC", "random_class_target_controls.json"),
        ("D_random_membership", "DRM", "random_membership_controls.json"),
    ):
        for control_seed in CONTROL_SEEDS:
            groups.append((variant, f"{label}_cs{control_seed}", variant, control_seed, None,
                           f"{variant}_cs{control_seed}_lam0.1", f"data/pathway/{filename}"))

    runs = {}
    for group, label, variant, control_seed, perm_id, folder, target in groups:
        for seed in TRAIN_SEEDS:
            exp_id = f"EXP_{len(runs) + 1:02d}_{label}_s{seed}"
            runs[exp_id] = dict(group=group, variant=variant, target_source=target,
                                training_seed=seed, control_seed=control_seed, perm_id=perm_id,
                                lambda_aux=BASELINE_LAMBDA if variant == "A" else AUX_LAMBDA,
                                epochs=EPOCHS, folds=list(FOLDS), save_models=group in ("A_gpu", "C"),
                                outdir=f"{BALANCED_ROOT}/{folder}/s{seed}")
    return runs


BALANCED_RUNS = balanced_runs()
