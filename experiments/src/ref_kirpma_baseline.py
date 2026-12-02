import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             balanced_accuracy_score, f1_score)

HIZLI_TEST = False
EPOCH = 1 if HIZLI_TEST else 20
SEEDS = [42, 43, 44]
LR = 1e-4
EXCLUDE_MULTI = True          # Exclude the nine multi-label images from the main experiment.
TAG = f"resnet18_lr{LR}_ep{EPOCH}_ex{int(EXCLUDE_MULTI)}"
SINIFLAR = ["peritoneum", "ovar", "tie"]
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

df = pd.read_csv("kirpma_split_v1.csv")
if EXCLUDE_MULTI:
    df = df[~df.cok_etiketli].reset_index(drop=True)
print("Crops used:", len(df)); print(df.sinif.value_counts(), "\n")
df["y"] = df.sinif.map({s: i for i, s in enumerate(SINIFLAR)})

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf_train = transforms.Compose([
    transforms.Resize((240, 240)), 
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(), transforms.Normalize(mean, std)
])

tf_eval = transforms.Compose([
    transforms.Resize((224, 224)), 
    transforms.ToTensor(), transforms.Normalize(mean, std)
])

class DS(Dataset):
    def __init__(self, d, tf):
        self.p, self.y, self.tf = d["yol"].tolist(), d["y"].values, tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        return self.tf(Image.open(self.p[i]).convert("RGB")), int(self.y[i])

def tahmin(model, d):
    dl = DataLoader(DS(d, tf_eval), batch_size=32, shuffle=False, num_workers=0)
    model.eval(); out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(torch.softmax(model(x.to(device)), 1).cpu().numpy())
    return np.concatenate(out)

def olc(d, P):
    y = d["y"].values
    auc = [roc_auc_score(y == j, P[:, j]) for j in range(3)]
    ap = [average_precision_score(y == j, P[:, j]) for j in range(3)]
    tahm = P.argmax(1)
    return auc, ap, balanced_accuracy_score(y, tahm), f1_score(y, tahm, average="macro")

ozet = []
for seed in SEEDS:
    df[[f"p_{s}" for s in SINIFLAR]] = np.nan
    fold_makro = []
    for k in range(5):
        torch.manual_seed(seed + k); np.random.seed(seed + k)
        tr = df[df.fold != k].reset_index(drop=True)
        te = df[df.fold == k]
        sayi = tr.y.value_counts().sort_index().values
        w = torch.tensor(sayi.sum() / (3 * sayi), dtype=torch.float32).to(device)
        kriter = nn.CrossEntropyLoss(weight=w)

        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 3)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCH)
        dl = DataLoader(DS(tr, tf_train), batch_size=16, shuffle=True, num_workers=0)
        for ep in range(1, EPOCH + 1):
            model.train(); toplam = 0
            for x, y in dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(); loss = kriter(model(x), y); loss.backward(); opt.step()
                toplam += loss.item() * len(y)
            sched.step()
            if ep % 5 == 0 or ep == EPOCH:
                print(f"[Seed {seed} Fold {k}] Epoch {ep}: loss={toplam/len(tr):.4f}")
        torch.save(model.state_dict(), f"cv_kirpma_{TAG}_s{seed}_fold{k}.pt")
        P = tahmin(model, te)
        df.loc[te.index, [f"p_{s}" for s in SINIFLAR]] = P
        auc, _, bacc, f1m = olc(te, P)
        fold_makro.append(np.mean(auc))
        print(f"[Seed {seed} Fold {k}] TEST {len(te)} crops  AUROC "
              + "  ".join(f"{s}={a:.3f}" for s, a in zip(SINIFLAR, auc))
              + f"  | balanced accuracy={bacc:.3f}  macro F1={f1m:.3f}\n")

    P = df[[f"p_{s}" for s in SINIFLAR]].values
    auc, ap, bacc, f1m = olc(df, P)
    print(f"=== SEED {seed}: PER-CLASS RESULTS (all folds pooled) ===")
    for j, s in enumerate(SINIFLAR):
        taban = (df.y == j).mean()
        print(f"{s:11s} n={int((df.y == j).sum()):3d}  AUROC={auc[j]:.3f}  AP={ap[j]:.3f} (baseline {taban:.3f})")
    print(f"Macro AUROC={np.mean(auc):.3f} (fold mean {np.mean(fold_makro):.3f} ± {np.std(fold_makro):.3f})  "
          f"Macro AP={np.mean(ap):.3f}  Balanced accuracy={bacc:.3f} (chance 0.333)  Macro F1={f1m:.3f}")
    tahm = np.array(SINIFLAR)[P.argmax(1)]
    print("\nConfusion matrix (rows: actual, columns: predicted):")
    print(pd.crosstab(df.sinif, pd.Series(tahm, name="tahmin")), "\n")
    ozet.append(np.mean(auc))
    df.to_csv(f"kirpma_tahminleri_{TAG}_s{seed}.csv", index=False)

if len(SEEDS) > 1:
    print(f"Macro AUROC across {len(SEEDS)} seeds: {np.mean(ozet):.3f} ± {np.std(ozet):.3f}")