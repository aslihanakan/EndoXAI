import glob
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

dosyalar = sorted(glob.glob("kirpma_tahminleri_resnet18_lr0.0001_ep20_ex1_s*.csv"))
print("Files:", dosyalar)
parcalar = [pd.read_csv(f) for f in dosyalar]
df = parcalar[0].copy()
for s in ["peritoneum", "ovar", "tie"]:
    df[f"p_{s}"] = np.mean([p[f"p_{s}"].values for p in parcalar], axis=0)
df["kenar"] = np.maximum(df.w, df.h)
rng = np.random.default_rng(0)

def auc_cift(d, a, b):
    d = d[d.sinif.isin([a, b])]
    y = (d.sinif == a).values
    if not (0 < y.sum() < len(y)):
        return np.nan
    skor = (d[f"p_{a}"] / (d[f"p_{a}"] + d[f"p_{b}"])).values
    return roc_auc_score(y, skor)

def auc_boyut(d, a, b):
    d = d[d.sinif.isin([a, b])]
    y = (d.sinif == a).values
    if not (0 < y.sum() < len(y)):
        return np.nan
    v = roc_auc_score(y, np.log(d.kenar.values))
    return max(v, 1 - v)                    # Discrimination regardless of direction.

def bootstrap(d, a, b, n=500):               # Resample by case or video group.
    d = d[d.sinif.isin([a, b])]
    gruplar = d.group.unique()
    idx = {g: d.index[d.group == g] for g in gruplar}
    s = []
    for _ in range(n):
        sec = rng.choice(gruplar, len(gruplar), replace=True)
        v = auc_cift(d.loc[np.concatenate([idx[g] for g in sec])], a, b)
        if not np.isnan(v):
            s.append(v)
    return np.percentile(s, [2.5, 97.5]) if s else (np.nan, np.nan)

print("\nPair            | Size overlap (px) | n_a / n_b | CNN AUROC, all crops | CNN AUROC in range [95% CI] | Size-only AUROC in range")
for a, b in [("tie", "peritoneum"), ("ovar", "peritoneum"), ("ovar", "tie")]:
    da, db = df[df.sinif == a].kenar, df[df.sinif == b].kenar
    lo = max(da.quantile(0.05), db.quantile(0.05))
    hi = min(da.quantile(0.95), db.quantile(0.95))
    if lo >= hi:
        print(f"{a} vs {b}: sizes do not overlap, so matched evaluation is unavailable")
        continue
    ic = df[(df.kenar >= lo) & (df.kenar <= hi)]
    na, nb = (ic.sinif == a).sum(), (ic.sinif == b).sum()
    ci = bootstrap(ic, a, b)
    print(f"{a} vs {b} | {lo:.0f}-{hi:.0f} | {na} / {nb} | {auc_cift(df, a, b):.3f} | "
          f"{auc_cift(ic, a, b):.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {auc_boyut(ic, a, b):.3f}")