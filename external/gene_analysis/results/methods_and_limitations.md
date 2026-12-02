# Gen analizi: yöntem ve kapsam

- Veri kaynağı: GSE141549.
- Kaynağın log dönüşümü, normalizasyon ve batch düzeltmesi
  uygulanmış birleşik matrisi kullanıldı; bu işlemler tekrarlanmadı.
- Ana karşılaştırma: peritoneal lezyonlar ve aynı kişilerin
  periton örnekleri (PP).
- Ana set: 20 kişi, 20 PP ve 30 lezyon örneği.
- Replicate olarak işaretlenmiş kayıtlar analiz setine alınmadı.
- Bir kişinin birden fazla lezyonu varsa prob düzeyinde
  ortalamaları alındı. Lezyon renkleri birlikte ele alındı.
- Aynı gen sembolüne ait problar ortalanarak gen düzeyinde
  matris oluşturuldu. Bu özetleme, prob/transkript farklılıklarını
  maskeleyebilir.
- Eşleştirilmiş limma modeli: ~ person_id + analysis_group.
- Gen anlamlılık ölçütü: BH-FDR < 0.05.
- Ek etki büyüklüğü eşiği uygulanmadı.
- Aynı platform duyarlılık analizi: 16 kişi.
- Yolak analizi: GO:BP ve Reactome; yüksek ve düşük genler ayrı.
- Yolak girdilerinde bire bir sembol–Ensembl eşleşmeleri kullanıldı.
- Eşleştirme sonrası arka plan: 18.393 benzersiz Ensembl kimliği.
- Yolak testlerinde FDR düzeltmesi kullanıldı.

## Yorumlama sınırları

- Aynı platform alt seti ana setle örtüşür; bağımsız doğrulama değildir.
- Zenginleşme, doğrudan yolak aktivitesi veya nedensellik göstermez.
- Doku hücre bileşimi ekspresyon farklılıklarına katkıda bulunabilir.
- Sonuçlar bu eşleştirilmiş alt seti temsil eder; bütün veri setini
  veya tüm endometriozis hastalarını temsil ettiği varsayılmamalıdır.
- Gen ve GLENDA görüntüleri aynı kişilere ait eşleşmiş veriler değildir.
- Bu analizden tek başına tanısal biyobelirteç veya görüntüden
  moleküler özellik tahmini iddiası çıkarılamaz.
