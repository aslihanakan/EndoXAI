# EndoXAI Colab eğitim kılavuzu

## Drive hazırlığı

1. Yerel `endoxai_colab_v2/` klasörünün tamamını Drive'ın **MyDrive** köküne yükleyin. Drive'da `endoxai_colab_v2/TRANSFER_SHA256.json` görünmeli. Eski `endoxai_colab/` klasörünü koruyun.
2. Colab'da `endoxai_colab_v2/notebooks/EndoXAI_Training.ipynb` dosyasını açın. **Çalışma zamanı → Çalışma zamanı türünü değiştir → GPU** seçin.
3. Notebook hücrelerini sırayla çalıştırın. Paket `/content/endoxai` içine hash doğrulamasıyla aktarılır. Aynı paket yeniden kullanılabilir. Bu konumda farklı bir kopya varsa temiz bir Colab oturumu açın.

Aktarım klasöründe eğitim kodu, doğrulanmış manifest, sınıf sözleşmesi, genetik hedef dosyaları, split ve eğitimde kullanılan 560 kırpma, testler, notebook ve bağımlılık listesi bulunur. Testlerde sentetik tahminler kullanılır. Colab'ın CUDA uyumlu PyTorch ve torchvision kurulumunu koruyun.

## Hücre sırası

| Hücre | Amaç |
|---|---|
| 1–5 | Drive bağlantısı, paket aktarımı, GPU/bağımlılık kontrolü, tam ön kontrol ve 30 komutluk dry-run |
| 6 | Ana sonuçlardan ayrı bir Drive klasöründe bir fold ve bir epoch GPU smoke testi |
| 7 | Ayrı Drive dizininde fold 0 kaydını bırakır. İkinci çağrı fold 0'ı atlar ve fold 1'i tamamlar |
| 8–10 | Sırasıyla training seed 42, 43 ve 44 için onar koşu. Bu hücreler gerçek eğitimi başlatır |
| 11–12 | 30 koşu ve 150 fold'un bütünlük doğrulaması, ardından bilimsel değerlendirme |
| 13 | Drive'da indirilebilir bir sonuç ZIP'i oluşturur |

Nihai çıktı ve loglar `/content/drive/MyDrive/endoxai_results/balanced_v1/` altına yazılır. Ön kontrol ve GPU testlerinin başarılı olmasından sonra eğitim hücrelerine geçin. Smoke ve resume test dizinleri `/content/drive/MyDrive/endoxai_checks/` altındadır. Bir alt süreç hata verirse manifest çalıştırıcısı o grubu durdurur. Hatanın ayrıntıları `logs/` içindedir. Yeni deneme ayrı bir log dosyası açar.

Colab oturumu kesilirse GPU çalışma zamanını yeniden seçin ve aynı paketi yükleyin. Hücre 1–5'i çalıştırıp kesilen training seed hücresini yeniden çalıştırın. Bitmiş koşular atlanır. Geçerli fold kayıtları yeniden kullanılır. Kesinti sırasında devam eden fold baştan çalışır. Resume aynı kodu, veri ve ağırlık kimliklerini, yazılım sürümlerini ve GPU ortamını gerektirir. Uyumsuzluk hatasında eski dosyaları koruyun ve aynı ortamı geri yükleyin. Aynı testin çıktısı için önceki geçerli Fold kayıtlarını farklı ortamlardan gelen fold'larla birleştirmeyin.

## Bilimsel çıktılar ve yerel aktarım

`analysis/` altında koşu ve seed metrikleri, seed eksenine göre ortalama ve örneklem standart sapması, ayrı ensemble metrikleri, eşleştirilmiş bootstrap CSV'si ve JSON raporu bulunur. Rastgele kontrollerde training-seed özeti control seed'leri, control-seed özeti training seed'leri ortalar. GPU ve yazılım bilgileri koşu bazında kaydedilir. Random Membership hedef RMS farkı JSON raporunda belirtilir.

Hücre 13'ün yazdığı ZIP'i `MyDrive/endoxai_results/exports/` içinden indirin ve yerelde yeni bir klasöre açın. Arşivdeki `balanced_v1/` altında doğrulanmış tahminler, fold kayıtları, loglar ve analiz çıktıları yer alır. A_gpu ve C ağırlıkları Drive'da saklanır. Yerelde de ağırlık gerekiyorsa hücre 13'te `INCLUDE_WEIGHTS = True` seçin. Ağırlıksız arşiv raporlama içindir. Yerelde `evaluate.py --check-only` ile model ağırlığı bütünlüğünü yeniden doğrulamak için ağırlıklı arşivi kullanın.
