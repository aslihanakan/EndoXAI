"""Veri: kirpma_split_v1.csv + fold'lar + A referansıyla aynı artırmalar.

A referansı (ref_kirpma_baseline.py) ile birebir aynı ön işleme:
  - cok_etiketli kırpmalar ana deneyden çıkarılır (560 kırpma kalır)
  - eğitim: Resize 240 -> RandomResizedCrop 224 (0.6-1, oran 0.9-1.1), yatay/dikey çevirme,
            20 derece dönme, ColorJitter 0.3
  - değerlendirme: Resize 224
Çalıştırma kökü: endoxai/ klasörü (yollar bu dosyaya göre hesaplanır, nereden çağırırsan çağır).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
CROPS_DIR = ROOT / "data" / "crops"
SPLIT_CSV = CROPS_DIR / "kirpma_split_v1.csv"

# contract/class_order.json -> image_class_ids ile aynı sırada olmalı (targets.check_contract bunu doğrular)
SINIFLAR = ["peritoneum", "ovar", "tie"]
PROB_COLS = [f"p_{s}" for s in SINIFLAR]

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

tf_train = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(0.3, 0.3, 0.3),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])
tf_eval = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD),
])


def load_split(exclude_multi: bool = True) -> pd.DataFrame:
    """Split CSV'yi yükler. Çıktıda A referansının CSV'siyle aynı sütunlar + 'y' olur."""
    df = pd.read_csv(SPLIT_CSV)
    if exclude_multi:
        multi = df["cok_etiketli"].astype(str).str.lower().eq("true")
        df = df[~multi]
    df = df.reset_index(drop=True)
    bilinmeyen = set(df["sinif"]) - set(SINIFLAR)
    assert not bilinmeyen, f"Beklenmeyen sınıf(lar): {bilinmeyen}"
    df["y"] = df["sinif"].map({s: i for i, s in enumerate(SINIFLAR)})
    return df


def crop_path(yol: str) -> str:
    """CSV'deki 'kirpmalar\\ann2_x.jpg' (Windows ayracı) -> data/crops/kirpmalar/ann2_x.jpg"""
    return str(CROPS_DIR / yol.replace("\\", "/"))


class CropDS(Dataset):
    """(görüntü, sınıf indeksi, yardımcı-hedef sınıf indeksi) döndürür.

    aux_idx verilmezse yardımcı hedef sınıfı gerçek sınıfın kendisidir (C deneyi).
    D deneylerinde (shuffled control) aux_idx karıştırılmış gelir.
    """

    def __init__(self, d: pd.DataFrame, tf, aux_idx=None):
        self.p = [crop_path(s) for s in d["yol"]]
        self.y = d["y"].values
        self.a = self.y if aux_idx is None else np.asarray(aux_idx)
        self.tf = tf

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        x = self.tf(Image.open(self.p[i]).convert("RGB"))
        return x, int(self.y[i]), int(self.a[i])