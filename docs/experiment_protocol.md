# EndoXAI Nihai Deney Protokolü (Dengeli Plan)

**Sürüm:** 3.0 (Sabitlenmiş Nihai Plan)  
**Tarih:** 26 Kasım 2026  
**Makine Okunabilir Manifest:** [experiments/configs/experiment_manifest.json](../experiments/configs/experiment_manifest.json)  
**Kapsam:** Toplam **30 koşu**, **150 fold** ve **3000 epoch** ile Google Colab GPU üzerinde yürütülecek nihai kontrollü deney protokolü.

---

## 1. Proje Amacı ve Bilimsel Varsayım

EndoXAI, GLENDA v1.5 laparoskopi görüntülerinden endometriozis lezyon tiplerini (`peritoneum`, `ovar`, `tie`/DIE) sınıflandırmayı ve GSE141549 transkriptom verisinden türetilmiş sınıf düzeyindeki biyolojik yolak profillerinin yardımcı hedef olarak sınıflandırma başarımına (özellikle düşük kesinlikli **DIE (`tie`)** sınıfına) etkisini araştırmayı amaçlar.

> [!IMPORTANT]
> **Temel Araştırma Varsayımı ve Klinik Sınırlar:**
> - **Farklı Hastalar / Kohortlar:** GLENDA görüntüleri ile GSE141549 genetik verileri **tamamen farklı hastalara** aittir. Eşleşme hasta bazlı değil, yalnızca **lezyon tipi sınıfı düzeyinde** bir araştırma varsayımıdır.
> - **TIE / DIE Eşleşmesi:** GLENDA'daki `tie` sınıfı, GSE141549'daki `deep` (`DiEIn`, `DiEB`, `REV`, `SuL`) grubu ile eşleştirilmiştir (`0: peritoneal/peritoneum`, `1: ovarian/ovar`, `2: deep/tie`).
> - **Çıkarım (Inference) Bağımsızlığı:** Yardımcı başlık yalnızca eğitim kaybına girer. Çıkarım sırasında modele yalnızca görüntü verilir; genetik veri gerekmez ve hastaya özel moleküler aktivite tahmini yapılmaz.
> - **Bilimsel Tarafsızlık:** Model C'nin referans Model A'ya veya kontrol modellerine kıyasla **başarılı çıkması garanti değildir**.

---

## 2. Sabit Eğitim Hiperparametreleri ve Ortam

Tüm deneylerde aşağıdaki parametreler **birebir sabit** tutulur (hiçbir $\lambda$ taraması yapılmayacaktır):
- **Donanım:** Google Colab GPU (Tesla T4 / eşdeğeri)
- **Omurga ve Başlık:** ImageNet ön eğitimli `ResNet18` + 3 sınıflı `fc` + 5 boyutlu lineer `aux` başlığı (aktivasyonsuz)
- **Çapraz Doğrulama:** 5-fold CV (hasta/vaka sızıntısı sıfır: 560 temiz kırpma, 98 vaka, 26 DIE vakası)
- **Epoch:** `20`
- **Öğrenme Oranı & Optimizatör:** `AdamW` (`lr=0.0001`, `weight_decay=0.01`), `CosineAnnealingLR` (`T_max=20`)
- **Batch Boyutları:** Eğitim `16`, Test `32`
- **Hedef Ölçeği:** Doğrudan JSON hedefleri (`legacy_scale=False`, ilave merkezleme/0.22'ye bölme yok)
- **Etkin $\lambda$:** Model A için `0.0`, yardımcı başlıklı tüm modeller (C, D1, D2, D_random_class, D_random_membership) için **`0.1`**
- **Ön İşleme, Artırma ve Kayıp:** Tüm modellerde aynı `tf_train` artırmaları, aynı ters sıklık sınıf ağırlıklı CE kaybı ve aynı MSE yardımcı kaybı.

### Referans Stratejisi ve Kapsam Dışı Öğeler:
- **Referans Koruma:** Esra'nın CPU referans sonuçları (`experiments/runs/A_ref/`) kesinlikle korunur ve üzerine yazılmaz.
- **Ana GPU Referansı (`A_gpu`):** Donanım ve PyTorch CUDA kayan nokta tutarlılığını sağlamak amacıyla yeni üretilecek `experiments/runs/balanced_v1/A_gpu/` sonuçları ana kontrollü karşılaştırmada (`C - A_gpu`) referans olarak kullanılacaktır.
- **Kapsam Dışı Tutulanlar:** Zaman ve hesaplama bütçesini dengeli tutmak amacıyla `D_sample` varyantı ve `control_seed` `44`, `55` aktif deney kapsamından çıkarılmıştır (kod desteği korunmaktadır).
- **Geçmiş Alternatifler:** Önceki aşamalarda tartışılan *Minimum Plan* (tek seed) ve *Genişletilmiş Plan* (5 control seed) aktif eğitim planından çıkarılmış, yerini bu dengeli 30 koşuluk nihai plana bırakmıştır.

> [!WARNING]
> **Bilimsel Sınırlılık — Random Membership Ölçek Farkı:**  
> `cnn_pathway_targets.json` ve `random_class_target_controls.json` matrislerinin RMS değeri **0.2243** iken, `random_membership_controls.json` matrislerinin RMS değeri tohumlara göre **0.374 – 0.509** aralığındadır. Bu doğal varyans farkı nedeniyle `D_random_membership` eğitiminde MSE kaybı daha büyük ölçekte başlayacaktır; bilimsel tutarlılık için kendiliğinden yeniden ölçeklendirme uygulanmaz ve bu durum sonuç yorumlamasında sınırlılık olarak belirtilir.

---

## 3. Nihai Deney Tablosu (30 Koşu / 150 Fold / 3000 Epoch)

| No | Deney Kimliği (`exp_id`) | Grup | Variant | Train Seed | Control Seed | Perm ID | $\lambda$ | Fold | Model Kaydı | Çıktı Dizini (`outdir`) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `EXP_01_A_gpu_s42` | `A_gpu` | `A` | 42 | - | - | 0.0 | 0..4 | Evet | `experiments/runs/balanced_v1/A_gpu/s42` |
| 2 | `EXP_02_A_gpu_s43` | `A_gpu` | `A` | 43 | - | - | 0.0 | 0..4 | Evet | `experiments/runs/balanced_v1/A_gpu/s43` |
| 3 | `EXP_03_A_gpu_s44` | `A_gpu` | `A` | 44 | - | - | 0.0 | 0..4 | Evet | `experiments/runs/balanced_v1/A_gpu/s44` |
| 4 | `EXP_04_C_s42` | `C` | `C` | 42 | - | - | 0.1 | 0..4 | Evet | `experiments/runs/balanced_v1/C_lam0.1/s42` |
| 5 | `EXP_05_C_s43` | `C` | `C` | 43 | - | - | 0.1 | 0..4 | Evet | `experiments/runs/balanced_v1/C_lam0.1/s43` |
| 6 | `EXP_06_C_s44` | `C` | `C` | 44 | - | - | 0.1 | 0..4 | Evet | `experiments/runs/balanced_v1/C_lam0.1/s44` |
| 7 | `EXP_07_D1_s42` | `D1` | `D_perm` | 42 | - | 0 | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/Dperm0_lam0.1/s42` |
| 8 | `EXP_08_D1_s43` | `D1` | `D_perm` | 43 | - | 0 | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/Dperm0_lam0.1/s43` |
| 9 | `EXP_09_D1_s44` | `D1` | `D_perm` | 44 | - | 0 | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/Dperm0_lam0.1/s44` |
| 10 | `EXP_10_D2_s42` | `D2` | `D_perm` | 42 | - | 1 | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/Dperm1_lam0.1/s42` |
| 11 | `EXP_11_D2_s43` | `D2` | `D_perm` | 43 | - | 1 | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/Dperm1_lam0.1/s43` |
| 12 | `EXP_12_D2_s44` | `D2` | `D_perm` | 44 | - | 1 | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/Dperm1_lam0.1/s44` |
| 13 | `EXP_13_DRC_cs11_s42` | `D_random_class` | `D_random_class` | 42 | 11 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs11_lam0.1/s42` |
| 14 | `EXP_14_DRC_cs11_s43` | `D_random_class` | `D_random_class` | 43 | 11 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs11_lam0.1/s43` |
| 15 | `EXP_15_DRC_cs11_s44` | `D_random_class` | `D_random_class` | 44 | 11 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs11_lam0.1/s44` |
| 16 | `EXP_16_DRC_cs22_s42` | `D_random_class` | `D_random_class` | 42 | 22 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs22_lam0.1/s42` |
| 17 | `EXP_17_DRC_cs22_s43` | `D_random_class` | `D_random_class` | 43 | 22 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs22_lam0.1/s43` |
| 18 | `EXP_18_DRC_cs22_s44` | `D_random_class` | `D_random_class` | 44 | 22 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs22_lam0.1/s44` |
| 19 | `EXP_19_DRC_cs33_s42` | `D_random_class` | `D_random_class` | 42 | 33 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs33_lam0.1/s42` |
| 20 | `EXP_20_DRC_cs33_s43` | `D_random_class` | `D_random_class` | 43 | 33 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs33_lam0.1/s43` |
| 21 | `EXP_21_DRC_cs33_s44` | `D_random_class` | `D_random_class` | 44 | 33 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_class_cs33_lam0.1/s44` |
| 22 | `EXP_22_DRM_cs11_s42` | `D_random_membership` | `D_random_membership` | 42 | 11 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs11_lam0.1/s42` |
| 23 | `EXP_23_DRM_cs11_s43` | `D_random_membership` | `D_random_membership` | 43 | 11 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs11_lam0.1/s43` |
| 24 | `EXP_24_DRM_cs11_s44` | `D_random_membership` | `D_random_membership` | 44 | 11 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs11_lam0.1/s44` |
| 25 | `EXP_25_DRM_cs22_s42` | `D_random_membership` | `D_random_membership` | 42 | 22 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs22_lam0.1/s42` |
| 26 | `EXP_26_DRM_cs22_s43` | `D_random_membership` | `D_random_membership` | 43 | 22 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs22_lam0.1/s43` |
| 27 | `EXP_27_DRM_cs22_s44` | `D_random_membership` | `D_random_membership` | 44 | 22 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs22_lam0.1/s44` |
| 28 | `EXP_28_DRM_cs33_s42` | `D_random_membership` | `D_random_membership` | 42 | 33 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs33_lam0.1/s42` |
| 29 | `EXP_29_DRM_cs33_s43` | `D_random_membership` | `D_random_membership` | 43 | 33 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs33_lam0.1/s43` |
| 30 | `EXP_30_DRM_cs33_s44` | `D_random_membership` | `D_random_membership` | 44 | 33 | - | 0.1 | 0..4 | Hayır | `experiments/runs/balanced_v1/D_random_membership_cs33_lam0.1/s44` |

---

## Google Colab GPU Ön Kontrolü

GPU çalışma zamanını seçin. Proje, sınıf sözleşmesi, `data/crops/kirpma_split_v1.csv`, `data/crops/kirpmalar/` ve `data/pathway/` aynı proje kökü altında erişilebilir olmalı. Google Drive kullanılacaksa çalışma zamanına bağlayın. Görüntü yolları proje köküne göre çözülür, `--results-root` ise yalnızca sonuç ve log yollarını taşır.

Colab'ın CUDA uyumlu `torch` ve `torchvision` kurulumunu kullanın. Diğer eğitim paketleri [requirements_train.txt](../requirements_train.txt) dosyasında listelenir. Bu paketlerden biri eksikse Colab ortamında `python -m pip install -r requirements_train.txt` komutunu `--upgrade` kullanmadan çalıştırın. Windows ortamı için ayrı bir kurulum adımı gerekmez.

Aşağıdaki komutlar eğitim başlatmaz. Dry-run CPU'da çalışır. Ön kontrol CUDA üzerinde küçük bir tensör ayırır, split ile 560 temiz kırpmayı kontrol eder, hedef sözleşmelerini ve çıktı yollarını doğrular. ImageNet ağırlıkları PyTorch önbelleğinde yoksa ilk ön kontrolde indirilir. `--results-root` altında grup ve seed dizinleri manifestteki `balanced_v1/` sonrasındaki adları kullanır. Loglar bu kökün `logs/` altına yazılır.

```bash
python experiments/src/run_manifest.py --dry-run
python experiments/src/run_manifest.py --preflight-only --results-root /content/drive/MyDrive/endoxai_results/balanced_v1
```

## 4. Kesinleştirilmiş Değerlendirme Metrikleri ve Analiz Kuralları

Sonuçlar görülmeden önce önceden belirlenen (pre-specified) değerlendirme hiyerarşisi:

1. **Birincil Metrikler (Primary Endpoints):**
   - **Makro AUROC** (3 sınıfın ortalama eğri altı alanı)
   - **DIE (`tie`) Average Precision (AP)** (klinik açıdan en zayıf ve kritik sınıf)
2. **İkincil Metrikler (Secondary Endpoints):**
   - Sınıf bazlı AUROC ve AP (`peritoneum`, `ovar`, `tie`)
   - Dengeli Doğruluk (`Balanced Accuracy`)
   - Makro F1 (`Macro F1`)
3. **Seed Bazlı Ortalama vs Ensemble Ayrımı:**
   - **Seed Bazlı Ortalama Metrikler (Ana Raporlama):** Her training seed (42, 43, 44) kendi içinde değerlendirilir ve sonuçlar **ortalama ± standart sapma** olarak raporlanır. Bu, tek bir modelin beklenen performansını ve kararlılığını gösterir.
   - **Ensemble Benzeri Metrikler (İsteğe Bağlı Ek Rapor):** Birden fazla seed'in olasılık tahminlerinin ($P$) ortalanıp ardından tek bir AUROC/AP hesaplanması yalnızca ek bir topluluk (ensemble) analizi olarak ayrı sunulur; seed ortalaması yerine kullanılmaz.
4. **İstatistiksel Karşılaştırma ve Bootstrap:**
   - Planlanan 5 ana karşılaştırma: $C - A_{\text{gpu}}$, $C - D1$, $C - D2$, $C - D_{\text{random\_class}}$, $C - D_{\text{random\_membership}}$.
   - 98 benzersiz vaka (`group`) üzerinden 1000 iterasyonlu eşleştirilmiş **cluster bootstrap (%95 GA)** uygulanır. Çoklu seed/control-seed koşuları pseudo-replication'ı önlemek için her bootstrap iterasyonu içinde ortalanır.
   - Çoklu karşılaştırma doğası nedeniyle güven aralıkları keşifsel olarak yorumlanır; %95 GA sıfırı içeriyorsa *"istatistiksel olarak anlamlı fark gösterilemedi"* olarak raporlanır.
