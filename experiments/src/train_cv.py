"""5 fold x tohum çapraz doğrulama: A, C, D_perm, D_sample, D_random_class, D_random_membership.

Kullanım (endoxai/ klasöründen, .venv aktifken):
  python experiments/src/train_cv.py --variant A --save-models
  python experiments/src/train_cv.py --variant C --lam 0.1 --save-models
  python experiments/src/train_cv.py --variant D_perm --perm-id 0 --lam 0.1
  python experiments/src/train_cv.py --variant D_random_class --control-seed 11 --lam 0.1
  python experiments/src/train_cv.py --variant D_random_membership --control-seed 11 --lam 0.1
  python experiments/src/train_cv.py --variant C --lam 0.1 --resume

Ayarlar A referansıyla aynıdır: ResNet18 (ImageNet), lr 1e-4, 20 epoch, AdamW (wd 1e-2),
cosine, sınıf ağırlıklı CE, batch 16, test batch 32, tohumlar 42/43/44, fold k için seed+k.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from controls import CONTROL_SEEDS, PERMS, VARIANTS, build_variant, perm_description  # noqa: E402
from dataset import (PROB_COLS, ROOT, SINIFLAR, SPLIT_CSV, CropDS, load_split, tf_eval,  # noqa: E402
                     tf_train)
from model_aux import AuxResNet18  # noqa: E402
from preflight import run_preflight  # noqa: E402
from provenance import capture_provenance, provenance_digest, sha256_file
from targets import (RANDOM_CLASS_JSON, RANDOM_MEMBERSHIP_JSON, TARGETS_JSON,  # noqa: E402
                     check_contract, class_distances, load_targets)
from training_protocol import (AUX_LAMBDA, BALANCED_RUNS, BASELINE_LAMBDA, DEFAULT_LR, EPOCHS, FOLDS,
                               OPTIMIZER, SCHEDULER, TEST_BATCH_SIZE, TRAIN_BATCH_SIZE, TRAIN_SEEDS,
                               WEIGHT_DECAY)

device = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_COLS = ["yol", "goruntu", "ann_id", "sinif", "case_id", "group", "fold", "y"]


def atomic_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def atomic_torch_save(state_dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state_dict, tmp)
    os.replace(tmp, path)


def get_targets_json_path(variant: str) -> Path:
    if variant == "D_random_class":
        return RANDOM_CLASS_JSON
    if variant == "D_random_membership":
        return RANDOM_MEMBERSHIP_JSON
    return TARGETS_JSON


def run_signature(variant, seed, control_seed, perm_id, lam, epochs, lr, legacy_scale, save_models):
    return {
        "variant": variant,
        "training_seed": seed,
        "control_seed": control_seed if variant in ("D_random_class", "D_random_membership") else None,
        "perm_id": perm_id if variant == "D_perm" else None,
        "lambda_aux": lam,
        "epochs": epochs,
        "lr": lr,
        "batch_size": TRAIN_BATCH_SIZE,
        "test_batch_size": TEST_BATCH_SIZE,
        "legacy_scale": legacy_scale,
        "save_models": save_models,
        "split_csv_sha256": sha256_file(SPLIT_CSV),
        "targets_json_sha256": sha256_file(get_targets_json_path(variant)),
        "data_version": "GLENDA_v1.5_clean560",
    }


def run_tag(sig: dict) -> tuple[str, str]:
    variant = sig["variant"]
    lam = sig["lambda_aux"]
    if variant == "A":
        name = "A"
    elif variant == "D_perm":
        name = f"Dperm{sig['perm_id']}_lam{lam}"
    elif variant in ("D_random_class", "D_random_membership"):
        name = f"{variant}_cs{sig['control_seed']}_lam{lam}"
    else:
        name = f"{'Dsample' if variant == 'D_sample' else variant}_lam{lam}"
    return name, f"resnet18_lr{sig['lr']}_ep{sig['epochs']}_ex1_{name}"


def verify_run_config(path: Path, run_sig: dict, exp_id: str | None, *, provenance=None):
    if not path.exists():
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict):
        raise ValueError(f"Geçersiz resume config: {path}")
    if provenance is not None and saved.get("provenance") != provenance:
        old = saved.get("provenance")
        changed = [key for key, value in provenance.items() if not isinstance(old, dict) or old.get(key) != value]
        raise ValueError(f"Resume için kayıtlı veri, kod veya ortam uyuşmuyor ({path}): {', '.join(changed)}")
    expected = run_sig if exp_id is None else dict(run_sig, exp_id=exp_id)
    for key, value in expected.items():
        if key not in saved or saved[key] != value:
            raise ValueError(f"Resume config uyumsuzluğu ({path}, alan '{key}'): kayıtlı={saved.get(key)}, yeni={value}")


def validate_final_oof_df(df: pd.DataFrame, expected_rows: int = 560, *, expected: pd.DataFrame | None = None):
    """Fold veya birleşik OOF CSV'nin şemasını, örneklerini ve olasılıklarını doğrular."""
    if expected is not None:
        expected_rows = len(expected)
    if len(df) != expected_rows:
        raise AssertionError(f"Beklenen {expected_rows} satır, bulunan {len(df)}")
    if not set(SAMPLE_COLS + PROB_COLS).issubset(df.columns):
        raise AssertionError("OOF CSV sütunları eksik")
    if df[SAMPLE_COLS].isna().any().any() or not df["yol"].is_unique:
        raise AssertionError("Eksik örnek kimliği veya yinelenen görüntü yolu")
    labels = df["sinif"].map({name: idx for idx, name in enumerate(SINIFLAR)})
    if not df["fold"].isin(FOLDS).all() or not df["y"].eq(labels).all():
        raise AssertionError("Geçersiz fold veya sınıf etiketi")
    if expected is not None:
        samples = df[SAMPLE_COLS].reset_index(drop=True)
        expected_samples = expected[SAMPLE_COLS].reset_index(drop=True)
        if not samples.equals(expected_samples):
            raise AssertionError("OOF örnek kimlikleri, etiketleri veya fold sırası split ile uyuşmuyor")
    P = df[PROB_COLS].to_numpy(dtype=float)
    if not (np.isfinite(P) & (P >= 0.0) & (P <= 1.0)).all():
        raise AssertionError("Geçersiz tahmin olasılıkları")
    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-4):
        raise AssertionError("Olasılık satır toplamları 1.0 değil")


def verify_fold_checkpoint(ckpt_dir: Path, outdir: Path, k: int, tag: str, seed: int,
                           run_sig: dict, expected: pd.DataFrame, exp_id: str | None = None):
    """Fold checkpoint'inin varlığını, şema uyumunu ve checksum bütünlüğünü doğrular."""
    meta_path = ckpt_dir / f"fold_{k}_meta.json"
    oof_path = ckpt_dir / f"fold_{k}_oof.csv"
    if not meta_path.exists() or not oof_path.exists():
        return False, None, "eksik dosya"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, None, "bozuk meta JSON"
    if not isinstance(meta, dict) or meta.get("completed") is not True:
        return False, None, "geçersiz tamamlanma kaydı"
    if type(meta.get("fold")) is not int or meta["fold"] != k:
        return False, None, "meta fold numarası uyuşmuyor"
    if exp_id is not None and meta.get("exp_id") != exp_id:
        return False, None, "meta deney kimliği uyuşmuyor"

    saved_sig = meta.get("signature", {})
    if not isinstance(saved_sig, dict):
        return False, None, "geçersiz deney imzası"
    for key, val in run_sig.items():
        if key not in saved_sig or saved_sig[key] != val:
            raise ValueError(
                f"Resume uyumsuzluğu (Fold {k}, alan '{key}'): kayıtlı={saved_sig.get(key)}, yeni={val}"
            )

    try:
        csv_data = oof_path.read_bytes()
        if hashlib.sha256(csv_data).hexdigest() != meta.get("oof_csv_sha256"):
            return False, None, "OOF CSV checksum uyuşmuyor"
        oof_df = pd.read_csv(io.BytesIO(csv_data))
        validate_final_oof_df(oof_df, expected=expected)
    except (OSError, ValueError, AssertionError) as exc:
        return False, None, f"bozuk OOF CSV: {exc}"

    if run_sig["save_models"]:
        pt_path = outdir / f"cv_kirpma_{tag}_s{seed}_fold{k}.pt"
        if not pt_path.is_file():
            return False, None, "eksik model ağırlığı (.pt)"
        try:
            if sha256_file(pt_path) != meta.get("model_pt_sha256"):
                return False, None, "model ağırlığı (.pt) checksum uyuşmuyor"
        except OSError:
            return False, None, "model ağırlığı (.pt) okunamadı"

    return True, oof_df, "OK"


def tahmin(model, d):
    dl = DataLoader(CropDS(d, tf_eval), batch_size=TEST_BATCH_SIZE, shuffle=False, num_workers=0)
    model.eval()
    out = []
    with torch.no_grad():
        for x, _, _ in dl:
            logits, _ = model(x.to(device))
            out.append(torch.softmax(logits, 1).cpu().numpy())
    return np.concatenate(out)


def olc(d, P):
    y = d["y"].values
    auc = [roc_auc_score(y == j, P[:, j]) for j in range(3)]
    ap = [average_precision_score(y == j, P[:, j]) for j in range(3)]
    tahm = P.argmax(1)
    return auc, ap, balanced_accuracy_score(y, tahm), f1_score(y, tahm, average="macro")


def main():
    global device
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--variant", choices=VARIANTS, required=True)
    ap_.add_argument("--lam", type=float, default=AUX_LAMBDA, help="yardımcı kayıp ağırlığı (A için 0 uygulanır)")
    ap_.add_argument("--perm-id", type=int, default=0, choices=range(len(PERMS)))
    ap_.add_argument("--control-seed", type=int, default=11, choices=CONTROL_SEEDS,
                     help="Gülçin'in genetik kontrol hedefleri için tohum (11, 22, 33, 44, 55; varsayılan: 11)")
    ap_.add_argument("--seeds", type=int, nargs="+", default=list(TRAIN_SEEDS))
    ap_.add_argument("--folds", type=int, nargs="+", choices=FOLDS, default=list(FOLDS),
                     help="çalıştırılacak fold'lar (varsayılan: 0 1 2 3 4)")
    ap_.add_argument("--epochs", type=int, default=EPOCHS)
    ap_.add_argument("--lr", type=float, default=DEFAULT_LR)
    scale = ap_.add_mutually_exclusive_group()
    scale.add_argument("--legacy-scale", action="store_true", help="eski deneysel ölçeklendirmeyi uygula")
    scale.add_argument("--raw-targets", dest="legacy_scale", action="store_false", help="JSON hedeflerini doğrudan kullan")
    ap_.set_defaults(legacy_scale=False)
    ap_.add_argument("--fast", action="store_true", help="1 epoch, 1 tohum (duman testi)")
    ap_.add_argument("--save-models", action="store_true", help=".pt ağırlıklarını da kaydet")
    ap_.add_argument("--resume", action="store_true", help="tamamlanan fold'ları doğrulayıp atlayarak kaldığı yerden devam et")
    ap_.add_argument("--exp-id", default=None, help="manifest deney kimliği (opsiyonel loglama için)")
    ap_.add_argument("--outdir", default=None)
    ap_.add_argument("--require-cuda", action="store_true", help="Nihai eğitim öncesinde CUDA ve preflight kontrollerini zorunlu tut")
    a = ap_.parse_args()
    if len(set(a.folds)) != len(a.folds):
        ap_.error("--folds yinelenen fold numarası içeriyor")

    epochs = 1 if a.fast else a.epochs
    seeds = a.seeds[:1] if a.fast else a.seeds
    lam = BASELINE_LAMBDA if a.variant == "A" else a.lam

    official = BALANCED_RUNS.get(a.exp_id)
    if official is not None:
        actual = dict(variant=a.variant, folds=a.folds, epochs=a.epochs, lambda_aux=lam, save_models=a.save_models,
                      control_seed=a.control_seed if a.variant.startswith("D_random_") else None,
                      perm_id=a.perm_id if a.variant == "D_perm" else None)
        if (a.fast or a.legacy_scale or a.lr != DEFAULT_LR or seeds != [official["training_seed"]]
                or any(official[key] != value for key, value in actual.items())):
            ap_.error(f"{a.exp_id}: eğitim argümanları dengeli deney protokolüyle uyuşmuyor")

    gpu_name = None
    if a.require_cuda or official is not None:
        if not a.outdir:
            ap_.error("CUDA zorunlu eğitim için --outdir gerekli")
        output = Path(a.outdir)
        try:
            gpu_name = run_preflight([output, *(output / "checkpoints" / f"s{seed}" for seed in seeds)])
        except RuntimeError as exc:
            ap_.exit(1, f"Preflight hatası: {exc}\n")
        device = "cuda"
    elif device == "cuda":
        gpu_name = torch.cuda.get_device_name()

    check_contract(SINIFLAR)
    T, yol_adlari = load_targets(variant=a.variant, control_seed=a.control_seed, legacy_scale=a.legacy_scale)
    print(f"Cihaz: {device} | GPU: {gpu_name or 'yok'}")
    cs_str = f" | Control Seed: {a.control_seed}" if "random" in a.variant else ""
    print(f"Varyant: {a.variant} | Etkin Lambda: {lam} (arg: {a.lam}){cs_str} | Training Seeds: {seeds} | Hedef Ölçeği: {'legacy_scale (0.22 bölenli)' if a.legacy_scale else 'doğrudan JSON (raw)'}")
    print("Sınıf vektörleri arası mesafe:", {k: round(v, 3) for k, v in class_distances(T).items()})

    if a.variant == "D_perm":
        print("Permütasyon:", perm_description(a.perm_id))

    run_sig = run_signature(a.variant, seeds[0], a.control_seed, a.perm_id, lam, epochs,
                            a.lr, a.legacy_scale, a.save_models)
    ad, tag = run_tag(run_sig)
    outdir = Path(a.outdir) if a.outdir else ROOT / "experiments" / "runs" / (ad + ("_fast" if a.fast else ""))
    outdir.mkdir(parents=True, exist_ok=True)

    df = load_split(exclude_multi=True)
    print("Kullanılan kırpma:", len(df))
    print(df.sinif.value_counts(), "\n")

    provenance = capture_provenance(df, run_sig, device, gpu_name,
                                    require_cached_weights=a.require_cuda or official is not None)
    env_info = provenance["env"]
    run_sig["provenance_sha256"] = provenance_digest(provenance)

    ozet = []
    for seed in seeds:
        df[PROB_COLS] = np.nan
        fold_makro = []
        ckpt_dir = outdir / "checkpoints" / f"s{seed}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        run_sig = dict(run_sig, training_seed=seed)

        cfg_path = ckpt_dir / "run_config.json"
        if a.resume and cfg_path.exists():
            verify_run_config(cfg_path, run_sig, a.exp_id, provenance=provenance)
        else:
            if a.resume and any(ckpt_dir.glob("fold_*_meta.json")):
                raise ValueError(f"Resume için koşu kaydı eksik: {cfg_path}")
            atomic_write_text(cfg_path, json.dumps({"exp_id": a.exp_id, **run_sig, "env": env_info,
                                                   "provenance": provenance}, indent=2, ensure_ascii=False))

        final_csv = outdir / f"kirpma_tahminleri_{tag}_s{seed}.csv"

        for k in a.folds:
            te = df[df.fold == k]
            if a.resume:
                try:
                    ok, oof_df, reason = verify_fold_checkpoint(ckpt_dir, outdir, k, tag, seed, run_sig, te, a.exp_id)
                except ValueError as exc:
                    ok, reason = False, str(exc)
                if ok:
                    df.loc[te.index, PROB_COLS] = oof_df[PROB_COLS].values
                    auc, _, bacc, f1m = olc(te, oof_df[PROB_COLS].values)
                    fold_makro.append(np.mean(auc))
                    print(f"[RESUME-ATLANDI] {ad} Seed {seed} Fold {k} doğrulandı (Makro AUROC={np.mean(auc):.3f}).")
                    continue
                print(f"[RESUME-UYARI] {ad} Seed {seed} Fold {k} geçersiz/eksik ({reason}); baştan eğitiliyor.")

            fold_t0 = time.time()
            torch.manual_seed(seed + k)
            np.random.seed(seed + k)
            tr = df[df.fold != k].reset_index(drop=True)
            sayi = tr.y.value_counts().sort_index().values
            w = torch.tensor(sayi.sum() / (3 * sayi), dtype=torch.float32).to(device)
            kriter = nn.CrossEntropyLoss(weight=w)

            model = AuxResNet18().to(device)
            T_used, aux_idx = build_variant(a.variant, T, tr.y.values, a.perm_id,
                                            rng=np.random.default_rng(seed * 100 + k))
            Tm = torch.tensor(T_used, dtype=torch.float32, device=device)

            opt = getattr(torch.optim, OPTIMIZER)(model.parameters(), lr=a.lr, weight_decay=WEIGHT_DECAY)
            sched = getattr(torch.optim.lr_scheduler, SCHEDULER)(opt, T_max=epochs)
            dl = DataLoader(CropDS(tr, tf_train, aux_idx), batch_size=TRAIN_BATCH_SIZE, shuffle=True, num_workers=0)
            last_ce = last_aux = 0.0
            for ep in range(1, epochs + 1):
                model.train()
                tce = taux = 0.0
                for x, y, ai in dl:
                    x, y, ai = x.to(device), y.to(device), ai.to(device)
                    opt.zero_grad()
                    logits, aux = model(x)
                    ce = kriter(logits, y)
                    loss = ce
                    if lam > 0:
                        mse = F.mse_loss(aux, Tm[ai])
                        loss = ce + lam * mse
                        taux += mse.item() * len(y)
                    loss.backward()
                    opt.step()
                    tce += ce.item() * len(y)
                sched.step()
                last_ce = tce / len(tr)
                last_aux = taux / len(tr)
                if ep == 1 or ep % 5 == 0 or ep == epochs:
                    if lam > 0:
                        w_aux = lam * last_aux
                        tot_loss = last_ce + w_aux
                        ratio = (w_aux / last_ce) if last_ce > 0 else 0.0
                        print(f"[{ad} Seed {seed} Fold {k}] Epoch {ep}: ce={last_ce:.4f} aux_mse={last_aux:.4f} "
                              f"(weighted_aux={w_aux:.4f}, total={tot_loss:.4f}, aux/ce_ratio={ratio:.1%})")
                    else:
                        print(f"[{ad} Seed {seed} Fold {k}] Epoch {ep}: ce={last_ce:.4f}")

            pt_hash = None
            if a.save_models:
                pt_path = outdir / f"cv_kirpma_{tag}_s{seed}_fold{k}.pt"
                atomic_torch_save(model.state_dict(), pt_path)
                pt_hash = sha256_file(pt_path)

            P = tahmin(model, te)
            df.loc[te.index, PROB_COLS] = P
            auc, _, bacc, f1m = olc(te, P)
            fold_makro.append(np.mean(auc))
            fold_duration = time.time() - fold_t0

            oof_df = df.loc[te.index].copy()
            validate_final_oof_df(oof_df, expected=te)
            oof_path = ckpt_dir / f"fold_{k}_oof.csv"
            atomic_write_csv(oof_df, oof_path)
            oof_hash = sha256_file(oof_path)

            meta = {
                "exp_id": a.exp_id,
                "fold": k,
                "completed": True,
                "duration_sec": round(fold_duration, 3),
                "metrics": {
                    "auroc_peritoneum": float(auc[0]),
                    "auroc_ovar": float(auc[1]),
                    "auroc_tie": float(auc[2]),
                    "macro_auroc": float(np.mean(auc)),
                    "balanced_accuracy": float(bacc),
                    "macro_f1": float(f1m),
                    "last_epoch_ce": float(last_ce),
                    "last_epoch_aux_mse": float(last_aux) if lam > 0 else 0.0,
                },
                "signature": run_sig,
                "env": env_info,
                "oof_csv_sha256": oof_hash,
                "model_pt_sha256": pt_hash,
            }
            atomic_write_text(ckpt_dir / f"fold_{k}_meta.json", json.dumps(meta, indent=2, ensure_ascii=False))

            print(f"[{ad} Seed {seed} Fold {k}] TEST {len(te)} kırpma ({fold_duration:.1f}s)  AUROC "
                  + "  ".join(f"{s}={x:.3f}" for s, x in zip(SINIFLAR, auc))
                  + f"  | dengeli doğruluk={bacc:.3f}  makro-F1={f1m:.3f}\n")

        eval_df = df[df.fold.isin(a.folds)]
        P = eval_df[PROB_COLS].values
        auc, apr, bacc, f1m = olc(eval_df, P)
        fold_bilgi = "fold'lar birleşik" if len(a.folds) == 5 else f"fold {','.join(map(str, a.folds))}"
        print(f"=== {ad} SEED {seed}: SINIF BAZLI ({fold_bilgi}) ===")
        for j, s in enumerate(SINIFLAR):
            taban = (eval_df.y == j).mean()
            print(f"{s:11s} n={int((eval_df.y == j).sum()):3d}  AUROC={auc[j]:.3f}  AP={apr[j]:.3f} (taban {taban:.3f})")
        print(f"Makro AUROC={np.mean(auc):.3f} (fold ort {np.mean(fold_makro):.3f} ± {np.std(fold_makro):.3f})  "
              f"Makro AP={np.mean(apr):.3f}  Dengeli doğruluk={bacc:.3f} (şans 0.333)  Makro-F1={f1m:.3f}\n")
        ozet.append(np.mean(auc))

        if len(a.folds) == 5:
            validate_final_oof_df(df, expected_rows=len(df))
        atomic_write_csv(df, final_csv)

    if len(seeds) > 1:
        print(f"[{ad}] Makro AUROC, {len(seeds)} tohum: {np.mean(ozet):.3f} ± {np.std(ozet):.3f}")
    print("Çıktı klasörü:", outdir)


if __name__ == "__main__":
    main()
