# Saat ve Cüzdan Görüntü Sınıflandırma (CNN)

Bu proje, BLG 407 Makine Öğrenmesi dersi 1. Proje Ödevi kapsamında geliştirilmiştir. Kendi çektiğim özgün görüntülerden oluşan veri seti üzerinde üç farklı CNN modeli eğitilmiş ve karşılaştırılmıştır.

## Proje Bilgileri

| | |
|---|---|
| Ad Soyad | Halil İbrahim Balık |
| Okul Numarası | 2212721046 |
| Ders | BLG 407 - Makine Öğrenmesi |
| Dönem | 2025-2026 Güz |

## Veri Seti

Projede kullanılan veri seti tamamen özgün olup, kendi çektiğim görüntülerden oluşmaktadır. Veri seti iki sınıf içermektedir: **Saat** ve **Cüzdan**.

| Özellik | Değer |
|---------|-------|
| Sınıf Sayısı | 2 |
| Görüntü Boyutu | 128x128 piksel |
| Train/Val Oranı | %85 / %15 |
| Veri Bölme Seed | 1337 |

Görüntüler farklı açılardan, farklı ışık koşullarında ve farklı arka planlarda çekilerek veri çeşitliliği sağlanmıştır.

## Model Karşılaştırması

Üç farklı model eğitilmiş ve test seti üzerinde değerlendirilmiştir:

| Model | Mimari | Test Accuracy | Test Loss | Açıklama |
|-------|--------|---------------|-----------|----------|
| Model 1 | VGG16 Transfer Learning | %88.10 | 1.7074 | ImageNet ağırlıkları + Fine-tuning |
| Model 2 | Temel CNN (2 Blok) | %80.95 | 0.4860 | Baseline (Dropout yok) |
| **Model 3** | **Geliştirilmiş CNN (3 Blok)** | **%90.48** | **0.6010** | **Hiperparametre optimizasyonu** |

## 1. Model 1: VGG16 Transfer Learning

### Mimari

VGG16 mimarisi ImageNet ağırlıkları ile yüklenmiş ve iki aşamalı eğitim uygulanmıştır:

- **Aşama 1 (Feature Extraction):** VGG16 katmanları dondurulmuş, yalnızca üst katmanlar eğitilmiştir.
- **Aşama 2 (Fine-tuning):** VGG16'nın son bloğu (block5) eğitime açılarak ince ayar yapılmıştır.

### Konfigürasyon

| Parametre | Değer |
|-----------|-------|
| Base Model | VGG16 (ImageNet) |
| Aşama 1 LR | 1e-4 |
| Aşama 2 LR | 1e-5 |
| Dropout | 0.5 |
| Dense Katman | 256 |
| Early Stopping | patience=10 (Stage 1), patience=5 (Stage 2) |

### Sonuç

Transfer learning ile %88.10 doğruluk elde edilmiştir. ImageNet'te öğrenilen genel özellikler (kenar, doku, şekil) saat ve cüzdan sınıflandırmasına kısmen transfer edilebilmiştir.

## 2. Model 2: Temel CNN (Baseline)

### Mimari

CIFAR-10 örneğindeki gibi basit bir CNN mimarisi tasarlanmıştır:

```
Conv2D(32) → MaxPooling → Conv2D(64) → MaxPooling → Flatten → Dense(128) → Dense(2)
```

### Bilinçli Tasarım Kararları

Model 2, baseline olarak kullanılmak üzere bilinçli olarak basit tutulmuştur:

- **Dropout YOK:** Overfitting etkisini gözlemlemek için
- **Augmentation YOK:** Ham veri performansını ölçmek için
- **BatchNorm YOK:** Temel mimari karşılaştırması için

### Konfigürasyon

| Parametre | Değer |
|-----------|-------|
| Filtreler | [32, 64] |
| Optimizer | Adam (LR=0.001) |
| Dense Katman | 128 |
| Batch Size | 32 |

### Sonuç

Baseline model %80.95 doğruluk elde etmiştir. Dropout ve regularizasyon olmaması nedeniyle overfitting gözlemlenmiştir.

## 3. Model 3: Geliştirilmiş CNN

### Hiperparametre Deneyleri

Model 2'yi geliştirmek için 6 farklı deney yapılmıştır:

| Deney | Filtreler | Batch | LR | Dropout | BatchNorm | Augment | Test Acc |
|-------|-----------|-------|-----|---------|-----------|---------|----------|
| 1 | [32,64,128] | 32 | 0.001 | 0.3 | ❌ | ❌ | %80.95 |
| 2 | [32,64,128] | 64 | 0.001 | 0.3 | ❌ | ❌ | %85.71 |
| **3** | **[32,64,128]** | **64** | **0.0002** | **0.4** | **✅** | **❌** | **%88.10** |
| 4 | [32,64,128,256] | 64 | 0.0002 | 0.5 | ✅ | ❌ | %52.38 |
| 5 | [32,64,128] | 64 | 0.0005 | 0.4 | ✅ | ✅ | %71.43 |
| 6 | [32,64,128,256] | 64 | 0.0002 | 0.4 | ✅ | ✅ | %50.00 |

### En İyi Konfigürasyon (Deney 3)

| Parametre | Değer |
|-----------|-------|
| Filtreler | [32, 64, 128] |
| Batch Size | 64 |
| Learning Rate | 0.0002 |
| Dropout | 0.4 |
| BatchNormalization | Evet |
| Data Augmentation | Hayır |

### Final Eğitim Sonucu

En iyi konfigürasyon ile final eğitimi yapılmış ve **%90.48** test doğruluğu elde edilmiştir.

## Hiperparametre Değişikliklerinin Etkisi

| Değişiklik | Etki |
|------------|------|
| Batch Size 32→64 | Daha stabil gradyan güncellemesi, %80.95→%85.71 |
| LR 0.001→0.0002 | Daha hassas öğrenme, %85.71→%88.10 |
| Dropout 0.3→0.4 | Overfitting azaldı, genelleme arttı |
| BatchNorm ekleme | Eğitim stabilizasyonu, daha hızlı yakınsama |
| 4 blok mimari | Küçük veri setinde overfitting, başarısız (%52.38) |

**Kritik Gözlem:** 4 blokluk derin mimari küçük veri setinde başarısız olmuştur. Bu durum, model kapasitesi ile veri miktarı arasındaki dengenin önemini göstermektedir.

## Sonuç ve Değerlendirme

### Hangi model neden daha iyi?

**Model 3 (%90.48)** en iyi performansı göstermiştir. Bunun nedenleri:

1. **Dropout (0.4):** Overfitting'i önleyerek genelleme yeteneği kazandırdı
2. **BatchNormalization:** Eğitimi stabilize etti ve daha hızlı yakınsama sağladı
3. **Düşük LR (0.0002):** Daha hassas ve kararlı optimizasyon
4. **Optimal derinlik (3 blok):** Veri seti boyutuna uygun model kapasitesi

### Transfer Learning Değerlendirmesi

**Avantajları:**
- Küçük veri setlerinde hızlı başlangıç sağlar
- Genel özellikler (kenar, doku, şekil) aktarılır

**Dezavantajları:**
- Domain gap: ImageNet sınıfları (hayvan, araç) ile saat/cüzdan arasında fark var
- Dondurulmuş katmanlar veri setine özel detayları öğrenemez

Bu projede sıfırdan eğitilen Model 3, veri setine özel özellikleri öğrenebildiği için VGG16'yı geçmiştir.

### Model 3 vs Model 2

Model 3, Model 2'ye göre **+9.53 puan** artış sağlamıştır:

- Dropout eklenmesi overfitting'i önledi
- BatchNorm gradyan akışını iyileştirdi
- 3 blok mimari daha zengin özellik hiyerarşisi sağladı
- Düşük LR daha kararlı optimizasyon sağladı

## Tekrarlanabilirlik

Tüm modellerde aynı seed değerleri kullanılarak adil karşılaştırma ve tekrarlanabilirlik sağlanmıştır:

| Parametre | Değer |
|-----------|-------|
| Model Seed | 42 |
| Veri Bölme Seed | 1337 |
| TF_DETERMINISTIC_OPS | 1 |

## Dosya Yapısı

```
CNN_siniflandirma/
├── Model1.ipynb          # VGG16 Transfer Learning
├── Model2.ipynb          # Temel CNN (Baseline)
├── Model3.ipynb          # Geliştirilmiş CNN + Hiperparametre Deneyleri
├── dataset.zip           # Özgün veri seti
└── README.md
```

## Kullanım

1. Repository'yi klonlayın:
```bash
git clone https://github.com/halilbalik/CNN_siniflandirma.git
cd CNN_siniflandirma
```

2. Google Colab'da notebook'ları açın

3. `dataset.zip` dosyasını Google Drive'a yükleyin

4. Notebook'ları sırasıyla çalıştırın:
   - Model1.ipynb → Transfer Learning sonuçları
   - Model2.ipynb → Baseline sonuçları
   - Model3.ipynb → Hiperparametre deneyleri ve final model

## Gereksinimler

- Python 3.x
- TensorFlow 2.x
- NumPy
- Matplotlib
- scikit-learn
- split-folders

## Kaynaklar

- [Keras VGG16 Documentation](https://keras.io/api/applications/vgg/)
- [ImageDataGenerator Documentation](https://keras.io/api/preprocessing/image/)
- BLG 407 Ders Notları - Evrişimli Sinir Ağları
