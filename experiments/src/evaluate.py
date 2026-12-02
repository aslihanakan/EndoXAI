"""Dengeli manifestin 30 OOF çıktısını doğrular ve vaka bazında karşılaştırır."""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score

from dataset import load_split
from provenance import sha256_file
from run_manifest import DEFAULT_MANIFEST, load_completed_oof, resolve_outdir, validate_balanced_manifest

SIN = ["peritoneum", "ovar", "tie"]
PC = [f"p_{s}" for s in SIN]
ROOT = Path(__file__).resolve().parents[2]
COMPARISONS = ("A_gpu", "D1", "D2", "D_random_class", "D_random_membership")
GROUPS = ("A_gpu", "C", *COMPARISONS[1:])
RMS_LIMITATION = ("Random Membership hedef RMS'i (aktif control seed'lerde 0.374–0.509), C ve Random Class "
                  "RMS'inden (0.2243) yüksektir. Aynı lambda altında yardımcı kaybın ölçeği farklı olabilir. "
                  "Protokol gereği hedefler yeniden ölçeklenmez.")


def load_run(folder):
    root_p = Path(folder)
    files = [
        p for p in root_p.rglob("kirpma_tahminleri_*_s*.csv")
        if "checkpoints" not in p.parts and not any(part.startswith("_smoke") for part in p.parts)
    ]
    files = sorted(files, key=lambda p: int(re.search(r"_s(\d+)\.csv$", p.name).group(1)))
    assert files, f"{folder} içinde tahmin CSV'si yok"
    dfs = [pd.read_csv(f) for f in files]
    for d in dfs:
        assert d[PC].notna().all().all(), f"{folder}: eksik tahmin var"
    return dfs


def stat(d, idx=None):
    """(makro AUROC, DIE AP). idx: satır indeksleri (bootstrap için)."""
    if idx is not None:
        d = d.iloc[idx]
    y, P = d["y"].values, d[PC].values
    auc = np.mean([roc_auc_score(y == j, P[:, j]) for j in range(3)])
    die_ap = average_precision_score(y == 2, P[:, 2])
    return auc, die_ap


def per_class(d):
    y, P = d["y"].values, d[PC].values
    auc = [roc_auc_score(y == j, P[:, j]) for j in range(3)]
    ap = [average_precision_score(y == j, P[:, j]) for j in range(3)]
    return auc, ap, balanced_accuracy_score(y, P.argmax(1))


def fold_macro(d):
    out = []
    for k in sorted(d.fold.unique()):
        s = d[d.fold == k]
        out.append(np.mean([roc_auc_score(s.y.values == j, s[PC].values[:, j]) for j in range(3)]))
    return np.array(out)


def summarize(name, dfs):
    pcs = [per_class(d) for d in dfs]
    pc = np.array([a + b + [c] for a, b, c in pcs])
    mak = np.array([stat(d)[0] for d in dfs])
    row = {"koşu": name, "tohum": len(dfs),
           "makro_AUROC": f"{mak.mean():.3f} ± {mak.std():.3f}",
           "AUROC_per/ovar/DIE": "/".join(f"{x:.3f}" for x in pc[:, :3].mean(0)),
           "AP_per/ovar/DIE": "/".join(f"{x:.3f}" for x in pc[:, 3:6].mean(0)),
           "dengeli_doğruluk": f"{pc[:, 6].mean():.3f}"}
    return row


def load_run_spec(spec: str):
    """Tek klasör veya 'Ad=klasor1,klasor2' / 'Ad=desen*' biçimindeki grup tanımını yükler."""
    if "=" in spec:
        name, pattern_str = spec.split("=", 1)
        folders = []
        for part in pattern_str.split(","):
            matched = sorted(glob.glob(part))
            folders.extend(matched if matched else [part])
        dfs = []
        for fld in folders:
            dfs.extend(load_run(fld))
        return name, dfs
    return Path(spec).name, load_run(spec)


def paired_bootstrap(ref, runs, B, seed=0, ref_minus_run=False):
    """Grup (vaka/video) bazlı bootstrap; aynı yeniden örneklem tüm koşullara uygulanır.
    Aynı hastaları veya farklı seed/control-seed tahminlerini bağımsız hasta gibi saymaz;
    her hasta örneklemi içinde tüm seed'lerin ortalamasını alarak kümelenmiş farkı hesaplar.
    """
    base = ref[0]
    fields = [key for key in ("yol", "fold", "case_id", "group", "y", "sinif") if key in base.columns]
    for name, dfs in {**runs, "referans": ref}.items():
        for d in dfs:
            if not d[fields].reset_index(drop=True).equals(base[fields].reset_index(drop=True)):
                raise ValueError(f"{name}: örnek kimlikleri, fold veya etiketler referansla uyuşmuyor")
    groups = base["group"].values
    by_g = {g: np.where(groups == g)[0] for g in np.unique(groups)}
    keys = list(by_g)
    rng = np.random.default_rng(seed)
    names = list(runs)
    diffs = {n: [] for n in names}
    y = base["y"].to_numpy()
    for _ in range(B):
        samp = rng.choice(len(keys), len(keys), replace=True)
        idx = np.concatenate([by_g[keys[i]] for i in samp])
        if len(np.unique(y[idx])) != len(SIN):
            continue
        r = np.mean([stat(d, idx) for d in ref], axis=0)
        res = {n: np.mean([stat(d, idx) for d in runs[n]], axis=0) for n in names}
        for n in names:
            diffs[n].append((r - res[n]) if ref_minus_run else (res[n] - r))
    out = {}
    for n in names:
        a = np.array(diffs[n])
        if not len(a):
            raise ValueError("Bootstrap yeniden örneklemlerinde üç sınıfın birlikte bulunduğu tekrar yok")
        out[n] = {"n_boot": len(a),
                  "dAUROC": (a[:, 0].mean(), *np.percentile(a[:, 0], [2.5, 97.5])),
                  "dDIE_AP": (a[:, 1].mean(), *np.percentile(a[:, 1], [2.5, 97.5]))}
    return out


def load_balanced_results(manifest_path, results_root):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_balanced_manifest(manifest)
    runs = manifest["runs"]
    paths = [resolve_outdir(run, results_root).resolve() for run in runs]
    if len(set(paths)) != len(runs):
        raise ValueError("Birden fazla koşu aynı fiziksel çıktı dizinini kullanıyor")
    split = load_split(exclude_multi=True)
    cases = split[["group", "case_id"]].drop_duplicates()
    if len(split) != 560 or len(cases) != 98 or not cases.group.is_unique or not cases.case_id.is_unique:
        raise ValueError("Dengeli değerlendirme için 560 örnek ve 98 tekil vaka/grup gerekli")
    verified = []
    errors = []
    for run, folder in zip(runs, paths):
        try:
            verified.append((run, load_completed_oof(run, folder, split, require_provenance=True)))
        except (OSError, ValueError, AssertionError, KeyError) as exc:
            errors.append(f"{run['exp_id']}: {exc}")
    if errors:
        raise ValueError(f"{len(verified)}/30 koşu doğrulandı. Eksik/geçersiz koşular:\n" + "\n".join(errors))
    first = verified[0][1].attrs["provenance"]
    for run, df in verified[1:]:
        recorded = df.attrs["provenance"]
        for key in ("code_sha256", "images_sha256", "class_contract_sha256", "imagenet"):
            if recorded[key] != first[key]:
                raise ValueError(f"{run['exp_id']}: koşular arası {key} uyuşmuyor")
    return verified


def metrics(df):
    auc, ap, bacc = per_class(df)
    return {"macro_auroc": float(np.mean(auc)), "die_ap": ap[2],
            **{f"auroc_{label}": value for label, value in zip(SIN, auc)},
            **{f"ap_{label}": value for label, value in zip(SIN, ap)},
            "balanced_accuracy": bacc, "macro_f1": f1_score(df.y, df[PC].to_numpy().argmax(1), average="macro")}


def balanced_report(verified, outdir, *, boot, manifest_path):
    runs = pd.DataFrame([
        {**{key: run[key] for key in ("exp_id", "group", "training_seed", "control_seed", "perm_id")},
         **{key: df.attrs["provenance"]["env"][key] for key in ("gpu", "python", "pytorch", "torchvision", "cuda", "cudnn")},
         **metrics(df)}
        for run, df in verified
    ])
    metric_cols = list(metrics(verified[0][1]))
    seed_means = []
    summaries = []
    ensemble = []
    groups = {group: [df for run, df in verified if run["group"] == group] for group in GROUPS}
    for group, frames in groups.items():
        table = runs[runs.group == group]
        for axis in ("training_seed", "control_seed"):
            means = table.groupby(axis)[metric_cols].mean()
            if means.empty:
                continue
            for seed, values in means.iterrows():
                seed_means.append({"group": group, "axis": axis, "seed": int(seed), **values.to_dict()})
            for metric in metric_cols:
                summaries.append({"group": group, "axis": axis, "n_seeds": len(means), "metric": metric,
                                  "mean": means[metric].mean(), "std": means[metric].std(ddof=1)})
        combined = frames[0].copy()
        combined[PC] = np.mean([df[PC].to_numpy() for df in frames], axis=0)
        ensemble.append({"group": group, "n_runs": len(frames), **metrics(combined)})

    bootstrap_seed = 0
    results = paired_bootstrap(groups["C"], {name: groups[name] for name in COMPARISONS},
                               boot, seed=bootstrap_seed, ref_minus_run=True)
    differences = []
    means = runs.groupby("group")[metric_cols].mean()
    for baseline, estimate in results.items():
        for metric, key in (("macro_auroc", "dAUROC"), ("die_ap", "dDIE_AP")):
            sampled, low, high = estimate[key]
            differences.append({"comparison": f"C - {baseline}", "metric": metric,
                                "estimate": float(means.loc["C", metric] - means.loc[baseline, metric]),
                                "bootstrap_mean": float(sampled), "ci95_low": float(low), "ci95_high": float(high),
                                "n_boot": estimate["n_boot"], "requested_boot": boot})
    outdir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("run_metrics", runs), ("seed_metrics", seed_means), ("summary", summaries),
                       ("ensemble_metrics", ensemble), ("paired_bootstrap", differences)):
        pd.DataFrame(rows).to_csv(outdir / f"{name}.csv", index=False)
    summary = {"total_runs": len(verified), "total_folds": sum(len(run["folds"]) for run, _ in verified),
               "reference": "A_gpu", "manifest_sha256": sha256_file(manifest_path),
               "bootstrap_seed": bootstrap_seed, "bootstrap_unit": "group", "random_membership_limitation": RMS_LIMITATION,
               "comparisons": differences}
    (outdir / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def legacy_report(a):

    ref_name, ref = load_run_spec(a.ref)
    runs = dict(load_run_spec(r) for r in a.runs)
    rows = [summarize(ref_name + " (ref)", ref)] + [summarize(n, d) for n, d in runs.items()]
    tab = pd.DataFrame(rows)
    print("\n== Özet (tohum/koşu ort ± std; fold'lar birleşik) ==")
    print(tab.to_string(index=False))

    # fold bazlı eşleştirilmiş fark (tohum ortalaması alınmış fold makro AUROC)
    rf = np.mean([fold_macro(d) for d in ref], axis=0)
    fark_yon = "ref - koşu" if a.ref_minus_run else "koşu - ref"
    print(f"\n== Fold bazlı makro AUROC farkı ({fark_yon}), fold 0..4 ==")
    for n, d in runs.items():
        m = np.mean([fold_macro(x) for x in d], axis=0)
        f = (rf - m) if a.ref_minus_run else (m - rf)
        print(f"{n:28s}", " ".join(f"{v:+.3f}" for v in f), f"| ort {f.mean():+.3f}")

    print(f"\n== Vaka bazlı bootstrap ({a.boot}x), fark = {fark_yon}, [%95 GA] ==")
    bs = paired_bootstrap(ref, runs, a.boot, ref_minus_run=a.ref_minus_run)
    for n, r in bs.items():
        m, lo, hi = r["dAUROC"]
        m2, lo2, hi2 = r["dDIE_AP"]
        print(f"{n:28s} dMakroAUROC {m:+.3f} [{lo:+.3f}, {hi:+.3f}]   dDIE_AP {m2:+.3f} [{lo2:+.3f}, {hi2:+.3f}]"
              f"   (geçerli örneklem {r['n_boot']})")
    output = a.out or ROOT / "experiments" / "results" / "summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(output, index=False)
    print("\nÖzet tablo kaydedildi:", output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--results-root")
    ap.add_argument("--outdir", type=Path, default=ROOT / "experiments" / "results" / "balanced_v1")
    ap.add_argument("--check-only", action="store_true", help="30 koşuyu doğrula, rapor üretme")
    ap.add_argument("--ref")
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--ref-minus-run", action="store_true")
    ap.add_argument("--out", type=Path, help="Eski --ref/--runs akışının özet CSV yolu")
    a = ap.parse_args()
    if a.boot < 1:
        ap.error("--boot pozitif olmalı")
    if a.ref or a.runs:
        if not (a.ref and a.runs) or a.check_only or a.results_root:
            ap.error("Eski karşılaştırma için --ref ve --runs birlikte kullanılmalı")
        return legacy_report(a)
    if a.out or a.ref_minus_run or a.boot != 1000:
        ap.error("Dengeli değerlendirme C - kontrol yönünü ve 1000 bootstrap tekrarını kullanır")
    try:
        verified = load_balanced_results(a.manifest, a.results_root)
        if not a.check_only:
            balanced_report(verified, a.outdir, boot=a.boot, manifest_path=a.manifest)
            print(f"Bilimsel değerlendirme kaydedildi: {a.outdir}")
    except (OSError, ValueError, AssertionError, KeyError) as exc:
        ap.exit(1, f"Değerlendirme durduruldu: {exc}\n")
    print("30/30 koşu, 150/150 fold doğrulandı.")


if __name__ == "__main__":
    main()
