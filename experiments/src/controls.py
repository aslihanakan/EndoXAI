"""Deney varyantları: A, C ve D (shuffled & biological controls).

  A                    : yardımcı başlık yok (λ=0). Esra'nın referansını yeniden üretir.
  C                    : önerilen. Gerçek sınıf -> gerçek yolak vektörü, kayıp = CE + λ·MSE.
  D_perm               : sınıf permütasyonu (derangement). Yolak vektörleri sınıflara yanlış atanır.
                         3 sınıfta hiçbir sınıfı kendi yerinde bırakmayan tam 2 derangement vardır (perm_id 0..1).
                         ÖNEMLİ BİLİMSEL NOT: D_perm sınıflar arası ayrıştırma bilgisini (separability)
                         hâlâ taşır; bu nedenle C ≈ D_perm çıkması biyolojik katkının tek başına kanıtı
                         olamaz, sadece geometrik ayrımın bir sonucudur.
  D_sample             : örnek düzeyinde karıştırma. Her eğitim kırpmasına rastgele bir sınıfın vektörü atanır;
                         sınıf bilgisini yok eder, saf gürültü düzenleyicisi alt sınırı verir.
  D_random_class       : Gülçin'in random_class_target_controls.json kontrolü (seed: 11, 22, 33, 44, 55).
                         Hedef matrisinin boyutunu (3x5), her koordinatın ortalama ve standart sapmasını korur;
                         biyolojik anlamı olmayan sentetik Gauss hedefleri sunar.
  D_random_membership  : Gülçin'in random_membership_controls.json kontrolü (seed: 11, 22, 33, 44, 55).
                         18.393 ölçülen gen evreninin 1:1 rastgele permütasyonudur. Yolak gen kümesi
                         boyutlarını ve örtüşmelerini tam korur; singscore puanlamasını gerçek hasta
                         verisinde rastgele genlerle yeniden hesaplayıp standardize eder.
"""
import itertools

import numpy as np

VARIANTS = ["A", "C", "D_perm", "D_sample", "D_random_class", "D_random_membership"]
CONTROL_SEEDS = [11, 22, 33, 44, 55]

# Hiçbir elemanı kendi yerinde bırakmayan gerçek derangement permütasyonları (3 sınıfta tam 2 adet: (1,2,0) ve (2,0,1))
PERMS = [p for p in itertools.permutations(range(3)) if all(p[i] != i for i in range(3))]


def build_variant(variant: str, T, y_train, perm_id: int = 0, rng=None):
    """(T_kullanılan [3,5], aux_idx [n_train]) döndürür.

    Yardımcı hedef = T_kullanılan[aux_idx[i]] (i. eğitim örneği için).
    Ana sınıflandırma etiketleri (y_train) BÜTÜN varyantlarda GERÇEK etiket olarak korunur.
    """
    y_train = np.asarray(y_train)
    if variant in ("A", "C", "D_random_class", "D_random_membership"):
        return T, y_train
    if variant == "D_perm":
        p = list(PERMS[perm_id])
        return T[p], y_train                       # sınıf c, T[p[c]] vektörünü alır; y_train değişmez
    if variant == "D_sample":
        assert rng is not None, "D_sample için rng gerekli"
        return T, rng.permutation(y_train)         # aux_idx permüte edilir, ana y_train değişmez
    raise ValueError(f"Bilinmeyen varyant: {variant}")


def perm_description(perm_id: int) -> str:
    names = ["peritoneal", "ovarian", "deep"]
    p = PERMS[perm_id]
    return ", ".join(f"{names[c]}<-{names[p[c]]}" for c in range(3))


def test_derangements():
    """Birim test: üretilen her permütasyonda hiçbir sınıf kendi yerinde kalmamalı."""
    assert len(PERMS) == 2, f"Beklenen 2 derangement, ancak {len(PERMS)} bulundu"
    for i, p in enumerate(PERMS):
        for c in range(3):
            assert p[c] != c, f"Permütasyon {i} ({p}) sınıf {c}'yi sabit bırakıyor!"
    print(f"Birim test GEÇTİ: {len(PERMS)} permütasyonun tamamı gerçek derangement (hiçbir sınıf sabit kalmıyor).")


if __name__ == "__main__":
    for i in range(len(PERMS)):
        print(i, PERMS[i], perm_description(i))
    test_derangements()