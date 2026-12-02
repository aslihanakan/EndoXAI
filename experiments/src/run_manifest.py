"""Manifest tabanlı eğitim otomasyonu (Yerel ve Google Colab uyumlu).

experiment_manifest.json dosyasını okuyarak 30 koşuluk nihai deneyi yönetir:
  - Yapılandırılmış parametreler ile komut metni tutarlılığını doğrular.
  - Seed, exp_id veya grup bazlı filtreleme yapar.
  - Dry-run ve resume modlarını destekler.
  - Her deney için ayrı log dosyası oluşturur; hata durumunda sonraki koşuya geçmez.
  - Google Drive sonuç dizini (--results-root) ile doğrudan Drive üzerine yazabilir.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from training_protocol import BALANCED_RUNS, DEFAULT_LR, FIXED_HYPERPARAMETERS, PLAN_NAME

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "experiments" / "configs" / "experiment_manifest.json"


def resolve_outdir(run: dict, results_root: str | None) -> Path:
    raw_out = Path(run["outdir"])
    if not results_root:
        return ROOT / raw_out if not raw_out.is_absolute() else raw_out
    base = Path(results_root)
    parts = raw_out.parts
    if "balanced_v1" in parts:
        idx = parts.index("balanced_v1")
        rel = Path(*parts[idx + 1:])
        return base / rel
    return base / raw_out.name


def validate_run_consistency(run: dict):
    """Yapılandırılmış parametrelerle manifestteki command metninin tutarlılığını doğrular."""
    cmd = run.get("command", "")
    # Bu metin yalnızca tutarlılık kontrolü için okunur. Gerçek komut argüman listesinden kurulur.
    lexer = shlex.shlex(cmd, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    lexer.escape = ""
    tokens = list(lexer)
    if run["exp_id"] in BALANCED_RUNS:
        expected = ["python", "experiments/src/train_cv.py", *train_args(run, run["outdir"], balanced=True)]
        if tokens != expected:
            raise ValueError(f"{run['exp_id']}: command alanı yürütülecek dengeli eğitim komutuyla uyuşmuyor")
        return

    def get_flag(flag):
        if flag in tokens:
            i = tokens.index(flag)
            return tokens[i + 1] if i + 1 < len(tokens) else None
        return None

    v = run["variant"]
    assert get_flag("--variant") == v, f"{run['exp_id']}: --variant uyuşmuyor ({get_flag('--variant')} != {v})"
    assert int(get_flag("--seeds")) == run["training_seed"], f"{run['exp_id']}: --seeds uyuşmuyor"

    if v != "A":
        lam_flag = get_flag("--lam")
        assert lam_flag is not None and float(lam_flag) == float(run["lambda_aux"]), (
            f"{run['exp_id']}: --lam uyuşmuyor ({lam_flag} != {run['lambda_aux']})")
    if v == "D_perm":
        assert int(get_flag("--perm-id")) == run["perm_id"], f"{run['exp_id']}: --perm-id uyuşmuyor"
    if v in ("D_random_class", "D_random_membership"):
        assert int(get_flag("--control-seed")) == run["control_seed"], f"{run['exp_id']}: --control-seed uyuşmuyor"
    if run.get("save_models"):
        assert "--save-models" in tokens, f"{run['exp_id']}: --save-models eksik"
    else:
        assert "--save-models" not in tokens, f"{run['exp_id']}: save_models=False ama komut --save-models içeriyor"

    assert get_flag("--outdir") == run["outdir"], f"{run['exp_id']}: --outdir uyuşmuyor"


def validate_balanced_manifest(manifest: dict):
    if manifest.get("plan_name") != PLAN_NAME:
        raise ValueError("Dengeli manifest plan_name alanı uyuşmuyor")
    fixed = manifest.get("fixed_hyperparameters")
    if not isinstance(fixed, dict):
        raise ValueError("fixed_hyperparameters eksik veya geçersiz")
    if extra := fixed.keys() - FIXED_HYPERPARAMETERS.keys():
        raise ValueError(f"fixed_hyperparameters tanımsız alanlar içeriyor: {', '.join(sorted(extra))}")
    for key, value in FIXED_HYPERPARAMETERS.items():
        if fixed.get(key) != value:
            raise ValueError(f"fixed_hyperparameters.{key}: beklenen {value!r}, bulunan {fixed.get(key)!r}")

    runs = manifest["runs"]
    if len(runs) != 30 or {run["exp_id"] for run in runs} != BALANCED_RUNS.keys():
        raise ValueError("Dengeli manifest 30 benzersiz resmi koşu kimliği içermeli")
    for run in runs:
        exp_id = run["exp_id"]
        for key, value in BALANCED_RUNS[exp_id].items():
            if key not in run or run[key] != value or (type(value) in (int, bool) and type(run[key]) is not type(value)):
                raise ValueError(f"{exp_id}.{key}: beklenen {value!r}, bulunan {run.get(key)!r}")
        if any(type(fold) is not int for fold in run["folds"]):
            raise ValueError(f"{exp_id}.folds: fold numaraları tam sayı olmalı")
        validate_run_consistency(run)
    if len({run["outdir"] for run in runs}) != 30:
        raise ValueError("Dengeli manifest çıktı dizinleri benzersiz olmalı")
    totals = {"total_runs": len(runs), "total_folds": sum(len(run["folds"]) for run in runs),
              "total_epochs": sum(len(run["folds"]) * run["epochs"] for run in runs)}
    if totals != {"total_runs": 30, "total_folds": 150, "total_epochs": 3000} or any(
        manifest.get(key) != value for key, value in totals.items()
    ):
        raise ValueError("Dengeli manifest toplamı 30 koşu, 150 fold ve 3000 fold-epoch olmalı")


def train_args(run: dict, outdir: Path | str, *, balanced: bool) -> list[str]:
    args = ["--variant", run["variant"], "--seeds", str(run["training_seed"]),
            "--epochs", str(run["epochs"]), "--folds", *map(str, run["folds"]),
            "--exp-id", run["exp_id"], "--outdir", str(outdir), "--lr", str(DEFAULT_LR)]
    if balanced or run["variant"] != "A":
        args.extend(["--lam", str(run["lambda_aux"])])
    if run["variant"] == "D_perm":
        args.extend(["--perm-id", str(run["perm_id"])])
    if run["variant"] in ("D_random_class", "D_random_membership"):
        args.extend(["--control-seed", str(run["control_seed"])])
    if run.get("save_models"):
        args.append("--save-models")
    if balanced:
        args.extend(["--raw-targets", "--require-cuda"])
    return args


def build_train_cmd(run: dict, outdir: Path, resume: bool) -> list[str]:
    """Yapılandırılmış manifest parametrelerinden train_cv.py komutunu oluşturur."""
    cmd = [sys.executable, str(ROOT / "experiments" / "src" / "train_cv.py"),
           *train_args(run, outdir, balanced=run["exp_id"] in BALANCED_RUNS)]
    if resume:
        cmd.append("--resume")
    return cmd


def load_completed_oof(run, outdir, split, *, require_provenance=False):
    """Doğrulanmış fold'larla birebir uyumlu nihai tahmin tablosunu döndürür."""
    import numpy as np
    import pandas as pd
    from provenance import provenance_digest, validate_balanced_provenance
    from train_cv import (FOLDS, PROB_COLS, run_signature, run_tag, validate_final_oof_df,
                          verify_fold_checkpoint, verify_run_config)

    ts = run["training_seed"]
    ckpt_dir = outdir / "checkpoints" / f"s{ts}"
    if sorted(run["folds"]) != list(FOLDS):
        raise ValueError("Beş fold gerekli")
    variant = run["variant"]
    sig = run_signature(variant, ts, run["control_seed"], run["perm_id"],
                        0.0 if variant == "A" else float(run["lambda_aux"]),
                        run["epochs"], DEFAULT_LR, False, run["save_models"])
    _, tag = run_tag(sig)
    config_path = ckpt_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError("Geçersiz koşu kaydı")
    if require_provenance or "provenance" in config:
        provenance = config.get("provenance")
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("Koşu köken kaydı eksik")
        if require_provenance:
            validate_balanced_provenance(provenance, sig)
        sig["provenance_sha256"] = provenance_digest(provenance)
    verify_run_config(config_path, sig, run["exp_id"])
    final_path = outdir / f"kirpma_tahminleri_{tag}_s{ts}.csv"
    if require_provenance and set(outdir.glob("kirpma_tahminleri_*.csv")) != {final_path}:
        raise ValueError("Nihai tahmin dosyası eksik veya birden fazla")
    final = pd.read_csv(final_path)
    validate_final_oof_df(final, expected=split)
    for k in FOLDS:
        expected = split[split.fold == k]
        ok, oof, reason = verify_fold_checkpoint(ckpt_dir, outdir, k, tag, ts, sig, expected, run["exp_id"])
        if not ok:
            raise ValueError(f"Fold {k}: {reason}")
        if not np.allclose(final.loc[expected.index, PROB_COLS], oof[PROB_COLS], rtol=0, atol=1e-12):
            raise ValueError(f"Fold {k}: birleşik OOF dosyası fold tahminleriyle uyuşmuyor")
    final.attrs["provenance"] = config.get("provenance")
    return final


def check_run_status(run: dict, outdir: Path, *, require_provenance=False) -> str:
    """Koşu durumunu döndürür: TAMAMLANDI, YARIM veya BEKLIYOR."""
    ts = run["training_seed"]
    ckpt_dir = outdir / "checkpoints" / f"s{ts}"
    if not any(outdir.glob(f"kirpma_tahminleri_*_s{ts}.csv")):
        return "YARIM" if ckpt_dir.exists() else "BEKLIYOR"

    from dataset import load_split

    try:
        load_completed_oof(run, outdir, load_split(exclude_multi=True), require_provenance=require_provenance)
    except (OSError, ValueError, AssertionError):
        return "YARIM"
    return "TAMAMLANDI"


def main():
    ap = argparse.ArgumentParser(description="EndoXAI Manifest Tabanlı Eğitim Otomasyonu")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST), help="Manifest JSON dosya yolu")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="Tüm koşuları ve durumlarını listele")
    mode.add_argument("--dry-run", action="store_true", help="Eğitim başlatmadan komutları ve durumu göster")
    mode.add_argument("--preflight-only", action="store_true", help="Colab GPU, veri ve çıktı kontrollerini eğitim olmadan çalıştır")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="Training seed filtresi (ör. 42)")
    ap.add_argument("--exp-ids", nargs="+", default=None, help="Belirli exp_id filtresi")
    ap.add_argument("--groups", nargs="+", default=None, help="Grup filtresi (A_gpu, C, D1, D2, vb.)")
    ap.add_argument("--resume", action="store_true", help="Tamamlanan koşuları atla, yarımları devam ettir")
    ap.add_argument("--results-root", default=None, help="Kayıt kök dizini (ör. Google Drive: /content/drive/MyDrive/endoxai_results/balanced_v1)")
    ap.add_argument("--log-dir", default=None, help="Deney loglarının yazılacağı klasör")
    a = ap.parse_args()

    manifest_path = Path(a.manifest)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        runs = manifest["runs"]
        balanced = (manifest_path.name == DEFAULT_MANIFEST.name or "plan_name" in manifest
                    or "fixed_hyperparameters" in manifest or any(r["exp_id"] in BALANCED_RUNS for r in runs))
        if balanced:
            validate_balanced_manifest(manifest)
        else:
            for r in runs:
                validate_run_consistency(r)
    except (OSError, ValueError, AssertionError, KeyError, TypeError) as exc:
        ap.error(f"Manifest geçersiz: {exc}")
    if a.preflight_only and not balanced:
        ap.error("--preflight-only dengeli deney manifesti gerektirir")

    # Filtreleme
    selected = runs
    if a.seeds:
        selected = [r for r in selected if r["training_seed"] in a.seeds]
    if a.exp_ids:
        selected = [r for r in selected if r["exp_id"] in a.exp_ids]
    if a.groups:
        selected = [r for r in selected if r["group"] in a.groups]

    if not selected:
        print("Filtreye uyan deney bulunamadı.")
        sys.exit(1)

    output_paths = {r["exp_id"]: resolve_outdir(r, a.results_root) for r in selected}
    if balanced and len({p.resolve() for p in output_paths.values()}) != len(selected):
        ap.error("Birden fazla deney aynı fiziksel çıktı dizinine yönlendiriliyor")
    log_dir = Path(a.log_dir) if a.log_dir else (
        Path(a.results_root) / "logs" if a.results_root else ROOT / "experiments" / "runs" / "balanced_v1" / "logs"
    )

    if a.preflight_only:
        from preflight import run_preflight

        dirs = [log_dir]
        for r in selected:
            outdir = output_paths[r["exp_id"]]
            dirs.extend([outdir, outdir / "checkpoints" / f"s{r['training_seed']}"])
        try:
            run_preflight(dirs)
        except RuntimeError as exc:
            ap.exit(1, f"Preflight hatası: {exc}\n")
        return

    try:
        statuses = {r["exp_id"]: check_run_status(r, output_paths[r["exp_id"]], require_provenance=balanced)
                    for r in selected}
    except (ImportError, RuntimeError, OSError) as exc:
        ap.exit(1, f"Durum doğrulanamadı. Eğitim bağımlılıklarını ve veri yollarını kontrol edin: {exc}\n")
    n_done = sum(1 for s in statuses.values() if s == "TAMAMLANDI")
    n_tot = len(selected)

    print(f"Manifest: {manifest_path.name} | Seçilen Koşu: {n_tot}/{len(runs)} | Tamamlanan: {n_done} | Kalan: {n_tot - n_done}")

    if a.list:
        print("\n{:<25s} {:<20s} {:<6s} {:<6s} {:<12s} {}".format(
            "EXP_ID", "VARIANT", "T_SEED", "C_SEED", "DURUM", "OUTDIR"))
        print("-" * 100)
        for r in selected:
            od = output_paths[r["exp_id"]]
            cs = str(r["control_seed"]) if r["control_seed"] is not None else "-"
            print("{:<25s} {:<20s} {:<6d} {:<6s} {:<12s} {}".format(
                r["exp_id"], r["variant"], r["training_seed"], cs, statuses[r["exp_id"]], od))
        return

    if not a.dry_run:
        pending = [r for r in selected if not a.resume or statuses[r["exp_id"]] != "TAMAMLANDI"]
        if balanced and pending:
            from preflight import check_output_dir, training_cuda

            try:
                training_cuda()
                check_output_dir(log_dir)
                for r in pending:
                    outdir = output_paths[r["exp_id"]]
                    check_output_dir(outdir)
                    check_output_dir(outdir / "checkpoints" / f"s{r['training_seed']}")
            except RuntimeError as exc:
                ap.exit(1, f"Preflight hatası: {exc}\n")
        elif pending:
            log_dir.mkdir(parents=True, exist_ok=True)

    for i, r in enumerate(selected, 1):
        eid = r["exp_id"]
        od = output_paths[eid]
        st = statuses[eid]
        pct = (i - 1) / n_tot * 100

        if a.resume and st == "TAMAMLANDI":
            print(f"[{i}/{n_tot} | %{pct:4.1f}] [ATLANDI - TAMAMLANDI] {eid} -> {od}")
            continue

        cmd = build_train_cmd(r, od, resume=a.resume)
        if a.dry_run:
            print(f"[{i}/{n_tot} | %{pct:4.1f}] [DRY-RUN | {st}] {eid}")
            print(f"    Komut: {' '.join(cmd)}")
            continue

        log_path = log_dir / f"{eid}.log"
        try:
            log_file = log_path.open("x", encoding="utf-8")
        except FileExistsError:
            log_path = log_dir / f"{eid}.{uuid4().hex}.log"
            log_file = log_path.open("x", encoding="utf-8")
        print(f"\n[{i}/{n_tot} | %{pct:4.1f}] [BAŞLATILIYOR] {eid} -> Log: {log_path}")
        with log_file as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    encoding="utf-8", bufsize=1,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"})
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
                lf.flush()
            proc.wait()
            if proc.returncode != 0:
                print(f"\n[HATA] {eid} başarısız oldu (exit code: {proc.returncode}). Detaylar: {log_path}")
                print("Fail-fast kuralı gereği sonraki koşuya geçilmedi.")
                sys.exit(proc.returncode)

    if not a.dry_run:
        print(f"\nTamamlandı! Seçilen {n_tot} koşunun tamamı başarıyla yürütüldü.")


if __name__ == "__main__":
    main()
