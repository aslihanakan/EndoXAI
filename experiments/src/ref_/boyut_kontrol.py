import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

SINIFLAR = ["peritoneum", "ovar", "tie"]
df = pd.read_csv("kirpma_split_v1.csv")
df = df[~df.cok_etiketli].reset_index(drop=True)
df["y"] = df.sinif.map({s: i for i, s in enumerate(SINIFLAR)})

X = np.c_[np.log(df.w), np.log(df.h), np.log(df.w * df.h)]
P = np.zeros((len(df), 3))
for k in range(5):
    tr, te = (df.fold != k).values, (df.fold == k).values
    clf = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X[tr], df.y[tr])
    P[te] = clf.predict_proba(X[te])

auc = [roc_auc_score(df.y == j, P[:, j]) for j in range(3)]
for s, a in zip(SINIFLAR, auc):
    print(f"{s:11s} AUROC={a:.3f}")
print(f"Macro AUROC={np.mean(auc):.3f}  Balanced accuracy={balanced_accuracy_score(df.y, P.argmax(1)):.3f}")
print("\nConfusion matrix:")
print(pd.crosstab(df.sinif, pd.Series(np.array(SINIFLAR)[P.argmax(1)], name="tahmin")))