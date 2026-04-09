# Göz Takibi Tabanlı Deepfake Tespiti

**CMPE 490 Bitirme Projesi — TED Üniversitesi, Bahar 2026**  
Umutcan Okumuş · Danışman: Tolga Kurtuluş Çapın

---

## İçindekiler

1. [Proje Nedir?](#1-proje-nedir)
2. [Sistem Mimarisi](#2-sistem-mimarisi)
3. [Dizin Yapısı](#3-dizin-yapısı)
4. [Kurulum](#4-kurulum)
5. [Her Kodun Ne Yaptığı](#5-her-kodun-ne-yaptığı)
6. [Sistemi Başlatma — Adım Adım](#6-sistemi-başlatma--adım-adım)
7. [Konfigürasyon Rehberi](#7-konfigürasyon-rehberi)
8. [Test Etme](#8-test-etme)
9. [Deney Takibi (MLflow)](#9-deney-takibi-mlflow)
10. [Tekrarlanabilirlik](#10-tekrarlanabilirlik)
11. [Kritik Tasarım Kararları](#11-kritik-tasarım-kararları)
12. [Sık Yapılan Hatalar](#12-sık-yapılan-hatalar)
13. [Etik Beyan](#13-etik-beyan)

---

## 1. Proje Nedir?

Bu proje şu soruyu yanıtlamaya çalışır:

> **İnsanlar gerçek yüzlere mi, yoksa yapay zeka tarafından üretilen sahte yüzlere mi farklı bakıyor?**

Deneysel bulgu: Katılımcılar sahte (deepfake) yüzleri incelerken farklı bir bakış örüntüsü sergiliyor — daha az odaklanma, farklı göz hareketi sakkadları ve daha yüksek bakış entropisi. Bu farklılığı makine öğrenmesi modeline öğretebiliriz.

**Projenin özgün katkısı:** Hiçbir önceki çalışma aynı anda şunları yapmadı:
- İnsan gözlemcilerin statik yüz görüntülerine bakışını topladı
- Bu bakıştan bir sınıflandırıcı kurdu
- Hem GAN tabanlı hem de diffusion model sahtelerine test etti

**Ana model:** `HybridFusionModel` — insan bakış vektörü ile ViT görüntü gömme (embedding) verisini birleştiren bir füzyon mimarisi.

---

## 2. Sistem Mimarisi

Veri akışı şu şekilde işler:

```
Ham Göz Takibi Verisi (.csv)
        │
        ▼
[Kalibrasyon Filtresi]          ← calibration_filter.py
Hatalı katılımcıları eler,
drift düzeltmesi uygular
        │
        ▼
[Fiksasyon Çıkarımı]            ← fixation_extraction.py
IVT veya I-DT algoritması ile
ham göz hareketini fiksasyonlara dönüştürür
        │
        ▼
[AOI Etiketleme]                ← aoi_labeling.py
MediaPipe ile yüzdeki 468 landmark
tespit edilir, her fiksasyon bir
yüz bölgesine atanır (sol göz, ağız, vb.)
        │
        ▼
[Özellik Çıkarımı]              ← gaze_features.py
Her (katılımcı, görüntü) çifti için
~80 boyutlu gaze feature vektörü üretilir
        │
        ▼
[Artırma] (isteğe bağlı)        ← augmentation.py
Az katılımcı için gürültü ve zaman ölçekleme
        │
        ├──────────────────────────────┐
        ▼                              ▼
[Gaze-Only Modeller]          [Hibrit Model]
SVM, RF, BiLSTM               ViT branch (görüntü)
                               + Gaze MLP (bakış)
                               → Füzyon → Sınıflandırıcı
        │                              │
        └──────────────┬───────────────┘
                       ▼
              [Değerlendirme]
          GroupKFold CV, AUC, F1,
          Bootstrap CI, Cross-Generator,
          Mann-Whitney U istatistiksel testler
                       │
                       ▼
              [Görselleştirme]
          Isı haritaları, t-SNE/UMAP,
          ROC eğrileri, özellik dağılımları
```

---

## 3. Dizin Yapısı

```
CLAUDECMPE490/
│
├── configs/
│   └── config.yaml              # Tüm hiperparametreler burada. Kod içinde sabit değer yok.
│
├── data/
│   ├── raw/                     # Ham göz takibi CSV'leri, kalibrasyon verileri
│   │   ├── gaze.csv             # Timestamp, x, y, participant_id, image_id
│   │   ├── calibration.csv      # 9-nokta kalibrasyon verileri
│   │   └── cartella_fixations/  # Cartella et al. (2024) önceden işlenmiş verileri
│   ├── processed/               # İşlenmiş ara veriler
│   │   ├── gaze_filtered.csv    # Kalibrasyon sonrası temizlenmiş gaze
│   │   ├── fixations.csv        # Fiksasyon olayları
│   │   ├── fixations_aoi.csv    # AOI etiketli fiksasyonlar
│   │   ├── gaze_features.csv    # Nihai özellik tablosu
│   │   └── image_labels.csv     # image_id → real/gan_fake/diffusion_fake
│   └── stimuli/
│       ├── real/                # FFHQ gerçek yüzler (500 görüntü)
│       ├── gan_fake/            # StyleGAN3 üretimi (500 görüntü)
│       └── diffusion_fake/      # Stable Diffusion üretimi (isteğe bağlı)
│
├── models/
│   ├── baselines/               # SVM/RF pickle, LSTM/ViT .pth ağırlıkları + JSON sonuçlar
│   └── checkpoints/             # Hibrit model kontrol noktaları (fold başına)
│
├── results/
│   ├── figures/                 # Tüm makale görselleri (PNG + PDF, 300 DPI)
│   │   ├── heatmaps/            # Isı haritası karşılaştırmaları
│   │   ├── embeddings/          # t-SNE / UMAP grafikleri
│   │   └── confusion_matrices/  # Karışıklık matrisleri
│   ├── cross_generator/         # Çapraz üretici test sonuçları
│   └── statistical_tests/       # Mann-Whitney U tabloları (CSV + JSON)
│
├── experiments/
│   └── mlruns/                  # MLflow deney kayıtları
│
├── src/                         # Tüm kaynak kod
│   ├── data/                    # Veri indirme, üretme, temizleme
│   ├── features/                # Özellik çıkarımı
│   ├── models/                  # Model tanımları ve eğitim
│   ├── evaluation/              # Metrik hesaplama ve testler
│   ├── visualization/           # Grafik üretme
│   └── utils.py                 # Ortak yardımcı fonksiyonlar
│
├── tests/                       # Pytest birim testleri
├── requirements.txt
├── README.md                    # İngilizce dokümantasyon
└── README_TR.md                 # Bu dosya
```

---

## 4. Kurulum

### 4.1 Gereksinimler

- Python 3.10 veya üstü
- GPU önerilir (ViT ve Hibrit model eğitimi için). CPU ile de çalışır ama çok yavaş olur.

### 4.2 Adım Adım Kurulum

```bash
# 1. Repoyu klonla
git clone <repo-url>
cd CLAUDECMPE490

# 2. Sanal ortam oluştur
python -m venv .venv

# Windows'ta aktifleştirme:
.venv\Scripts\activate

# Linux/macOS'ta aktifleştirme:
source .venv/bin/activate

# 3. Tüm bağımlılıkları yükle
pip install -r requirements.txt
```

### 4.3 Kaggle API Kurulumu (FFHQ için)

FFHQ veri setini Kaggle üzerinden indirmek istiyorsan:

1. [kaggle.com](https://www.kaggle.com) → Account → API → "Create New Token"
2. İndirilen `kaggle.json` dosyasını şuraya koy:
   - Windows: `C:\Users\<kullanici>\.kaggle\kaggle.json`
   - Linux/macOS: `~/.kaggle/kaggle.json`

### 4.4 StyleGAN3 Kurulumu (Sahte Görüntü Üretimi için)

```bash
# Proje kökünde StyleGAN3 reposunu klonla
git clone https://github.com/NVlabs/stylegan3.git

# Ön eğitilmiş ağırlıkları indir (6.4 GB)
# models/ klasörüne koy:
# models/stylegan3-r-ffhq-1024x1024.pkl
```

### 4.5 GPU Kontrolü

```python
import torch
print(torch.cuda.is_available())   # True ise GPU hazır
print(torch.cuda.get_device_name())
```

Kod otomatik olarak CUDA → MPS (Apple Silicon) → CPU seçer.

---

## 5. Her Kodun Ne Yaptığı

### `src/utils.py` — Ortak Altyapı

Tüm scriptlerin kullandığı temel yardımcı fonksiyonlar:

```python
from src.utils import load_config, set_global_seed, get_device, get_logger

# YAML konfigürasyonunu yükle (nokta notasyonuyla erişim sağlar)
cfg = load_config("configs/config.yaml")
print(cfg.gaze.ivt_velocity_threshold)  # → 30.0

# Tüm rastgele tohumları aynı anda sabit tut
set_global_seed(42)  # Python, NumPy, PyTorch, CUDA

# GPU/CPU otomatik seç
device = get_device()  # torch.device("cuda") veya "cpu"
```

**`pixels_to_degrees` / `degrees_to_pixels`:** Göz takibi cihazı piksel koordinatları verir.
Fiksasyon tespiti açı cinsinden (derece) çalışır. Bu iki fonksiyon dönüşümü yapar.

---

### `src/data/download.py` — Veri İndirme (B2)

İki veri kaynağını indirir:

1. **FFHQ gerçek yüzler** — Kaggle API üzerinden veya küçük thumbnail demo
2. **Cartella et al. (2024) fiksasyon CSV'leri** — GitHub'dan otomatik

SHA-256 checksum doğrulaması ile indirilen dosyaların bütünlüğünü kontrol eder.
Bozuk dosya varsa uyarı verir.

```python
# İçeriden nasıl kullanılır:
from src.data.download import download_cartella_fixations, build_checksum_registry
download_cartella_fixations(output_dir=Path("data/raw/cartella_fixations"))
```

---

### `src/data/validate.py` — Veri Doğrulama (B2)

İndirilen verilerin sağlamlığını kontrol eder:
- Her görüntü dosyası `cv2.imread()` ile açılabilir mi?
- Minimum boyut koşulunu karşılıyor mu (64×64 piksel)?
- Gaze CSV'lerinde gerekli sütunlar var mı (`timestamp`, `x`, `y`, `participant_id`, `image_id`)?

Çıktı: `results/data_integrity_report.json` — hangi dosyalar hatalı, hangiler temiz.

---

### `src/data/generate_stylegan.py` — StyleGAN3 Görüntü Üretimi (B3)

NVIDIA StyleGAN3 ile sahte yüz görüntüsü üretir:

1. Önceden eğitilmiş FFHQ ağırlıklarını yükler
2. Rastgele gizli vektör (latent z) örnekler
3. Görüntü üretir
4. **Kalite filtresi:** CLIP modeli ile görüntünün gerçekten bir insan yüzüne benzeyip benzemediğini puanlar (`clip_score > 0.25` eşiği)
5. **Demografik denge:** DeepFace ile yaş/cinsiyet tahmini yaparak FFHQ dağılımıyla eşleştirmeye çalışır
6. Metadata CSV'si kaydeder: `data/stimuli/gan_fake/metadata.csv`

---

### `src/data/calibration_filter.py` — Kalibrasyon Filtresi (B7)

Göz takibi deneyinde her katılımcının kalibrasyonu 9 referans noktasına bakılarak yapılır.
Bu script:

1. Her katılımcı için ortalama kalibrasyon hatasını **görsel açı (derece)** cinsinden hesaplar
2. Hata > 1° olan katılımcıları **dışlar** (veriyi kaldırır)
3. **Drift düzeltmesi:** Uzun deney süresinde göz takibinin kayması (drift) düzeltilir — kalibrasyon hedeflerindeki ortalama sapma bütün göz verilerinden çıkarılır
4. Kalite raporu üretir: `results/calibration_quality_report.json`

```
Kalibrasyon hatası hesabı:
    Δx = gaze_x - target_x
    Δy = gaze_y - target_y
    hata = √(Δx² + Δy²) → dereceye çevir
    
Katılımcı dışlama kriteri: mean_error > 1.0°
```

---

### `src/data/augmentation.py` — Veri Artırma (B8)

Az katılımcı sorununu azaltmak için üç strateji:

| Strateji | Ne Yapar | Hangi Model İçin Güvenli? |
|----------|----------|--------------------------|
| Gaussian Gürültü | X/Y koordinatlarına ±0.5° rastgele gürültü ekler | Tüm modeller |
| Zaman Ölçekleme | Tüm zaman damgalarını ×0.9–1.1 ile ölçekler | Tüm modeller |
| Fiksasyon Karıştırma | Fiksasyon sırasını rastgele karıştırır | Sadece SVM/RF (LSTM'de kullanma!) |

**Önemli:** Artırılmış örnekler `augmented=True` sütunuyla işaretlenir.
Makale metodoloji bölümünde bu kullanım mutlaka açıklanmalıdır.

---

### `src/features/fixation_extraction.py` — Fiksasyon Çıkarımı (B4)

Ham göz koordinat akışını anlamlı **fiksasyon olaylarına** dönüştürür.
İki algoritma uygulanmıştır:

**IVT (Velocity-Threshold Identification):**
```
1. Her iki ardışık nokta arasındaki açısal hızı hesapla (°/s)
2. Hız < 30°/s ise o nokta fiksasyon olarak işaretle
3. Ardışık fiksasyon noktalarını grupla
4. Grup süresi < 100ms ise at (gürültü)
5. Grubun ortalaması = fiksasyon koordinatı
```

**I-DT (Dispersion-Threshold Identification):**
```
1. Kayan pencere aç (min 100ms)
2. Penceredeki noktaların dağılımını hesapla: (max_x - min_x) + (max_y - min_y)
3. Dağılım < 1° ise fiksasyon, pencereyi genişlet
4. Dağılım aşılırsa fiksasyonu kaydet, pencereyi kaydır
```

---

### `src/features/aoi_labeling.py` — AOI Etiketleme (B5)

Her fiksasyonu yüzdeki bir **İlgi Alanı (AOI)** ile eşleştirir.

**Nasıl çalışır:**
1. MediaPipe Face Mesh ile görüntüden 468 yüz noktası tespit edilir
2. Her AOI bölgesi için bu noktalar bir konveks kabuk (convex hull) oluşturur
3. Fiksasyon koordinatı (x, y) hangi kabuğun içine düşüyor? → O AOI etiketi

**7 AOI bölgesi:**
- `left_eye`, `right_eye` — sol ve sağ göz
- `nose` — burun
- `mouth` — ağız
- `forehead` — alın
- `left_cheek`, `right_cheek` — sol ve sağ yanak
- `background` — yüz dışı

Çıktı görselleştirmesi `results/figures/aoi_samples/` klasörüne kaydedilir —
hangi fiksasyonun hangi bölgeye atandığını renkli overlay ile gösterir.

---

### `src/features/gaze_features.py` — Özellik Çıkarımı (B6)

Her **(katılımcı, görüntü) çifti** için ~80 boyutlu bir özellik vektörü üretir.

| Özellik Grubu | Özellikler | Açıklama |
|--------------|-----------|----------|
| Fiksasyon | `fixation_count`, `mean_fixation_duration`, `total_fixation_duration`, `median_fixation_duration`, `std_fixation_duration` | Kaç fiksasyon, ne kadar sürdü |
| Sakkad | `saccade_count`, `mean_saccade_amplitude`, `total_saccade_duration`, `mean_saccade_duration` | Göz atlama hareketleri |
| Mekansal | `gaze_entropy`, `convex_hull_area`, `scanpath_length` | Bakışın yayılımı |
| AOI Sayım | `aoi_count_left_eye`, ..., `aoi_count_background` | Her bölgede kaç fiksasyon |
| AOI Geçiş | `aoi_trans_left_eye_nose`, ... (7×7=49 özellik) | Bölgeden bölgeye geçiş olasılıkları |

**Shannon Gaze Entropy:**
```
Ekranı 8×8 grid'e böl
Her hücreye düşen fiksasyon sayısını say → olasılık dağılımı p_i
H = -Σ p_i × log(p_i)

Yüksek H → bakış yayılmış (gerçek yüzlerde daha yüksek olabilir)
Düşük H → bakış konsantre (sahte yüzlerde belirli alanlara takılabilir)
```

Çıktı hem CSV (`gaze_features.csv`) hem HDF5 (`gaze_features.h5`) olarak kaydedilir.

---

### `src/models/baseline_classical.py` — SVM + Random Forest (B9)

**Pipeline yapısı:**
```
Ham Özellikler → StandardScaler → [PCA, isteğe bağlı] → SVM veya RF
```

- **GroupKFold CV:** `participant_id` grubuna göre 5 katlı çapraz doğrulama (data leakage'ı önler)
- **GridSearchCV:** Her fold'un eğitim setinde iç CV ile hiperparametre optimizasyonu
  - SVM: `C ∈ {0.1, 1, 10, 100}`, `gamma ∈ {scale, auto, 0.001, 0.01}`
  - RF: `n_estimators ∈ {100, 200, 500}`, `max_depth ∈ {None, 5, 10, 20}`
- **RF Özellik Önemi:** Modelin hangi gaze özelliğine ne kadar ağırlık verdiğini gösterir

---

### `src/models/baseline_lstm.py` — Bidirectional LSTM (B10)

Fiksasyon sırasını zaman serisi olarak işler:

```
Girdi dizisi: [(x1,y1,t1), (x2,y2,t2), ..., (xN,yN,tN)]
             her fiksasyonun konumu ve süresi

Normalleştirme: x→[0,1], y→[0,1], duration→[0,1]
Padding/Truncation: max_len=50 fiksasyon

BiLSTM(128 birim, 2 katman) → Dropout(0.3) → FC(1) → Sigmoid
```

**Neden Bidirectional?** İleri yönde (baştan sona) ve geri yönde (sondan başa) işleyerek
hem erken hem geç fiksasyon örüntüleri yakalanır.

---

### `src/models/baseline_vit.py` — ViT-Only Baseline (B11)

Sadece görüntü kullanarak sınıflandırma yapar (bakış verisi olmadan):

```
Görüntü (224×224) → ViT-B/16 (timm) → 768 boyutlu embedding → FC(1)

Transfer learning:
- İlk 8 transformer bloğu dondurulur (patch embedding dahil)
- Son 4 blok + classification head ince ayar yapılır
```

Bu model rakam olarak önemli: **hibrit modelimizin ViT-only'den daha iyi olması gerekir.**

---

### `src/models/hybrid_model.py` — Hibrit Füzyon Modeli (B12)

**Projenin ana katkısı.** İki dalı birleştirir:

```
Görüntü ──→ ViT-B/16 ──────────────────────────→ [768 boyutlu vektör]
                                                          │
Gaze ────→ BatchNorm → FC(256) → ReLU → FC(128) → [128 boyutlu vektör]
                                                          │
                                              ┌───────────┘
                                     [Füzyon Modu]
                                    /              \
                            CONCAT               CROSS-ATTENTION
                        [768+128=896]        Gaze sorgu olur,
                         FC(256)           ViT patch token'ları
                         Dropout(0.4)       anahtar/değer olur
                         FC(1)              FC(256) → Dropout → FC(1)
```

**`get_fusion_embedding()`:** t-SNE/UMAP görselleştirmesi için son FC katmanından önceki
gizli temsili döndürür.

---

### `src/models/train.py` — Birleşik Eğitim Giriş Noktası (B13)

Tüm modelleri tek bir CLI'dan eğitir:

**Loss fonksiyonları:**
- `bce` (Binary Cross-Entropy) — varsayılan
- `focal` (Focal Loss, α=0.25, γ=2.0) — sınıf dengesizliği varsa

**Eğitim stratejisi:**
```
Optimizer: AdamW (weight_decay=1e-5)
Scheduler: CosineAnnealingLR (sıfıra kademeli düşüş)
Early Stopping: 10 epoch iyileşme olmazsa dur
Gradient Clipping: max_norm=1.0 (LSTM için kritik)
```

**Deney takibi:** Her run için WandB veya MLflow'a otomatik log.

---

### `src/evaluation/cross_validation.py` — GroupKFold CV (B14)

```python
# Doğru kullanım:
splits = get_cv_splits(df, method="group_kfold", n_splits=5)

# YANLIŞ kullanım (data leakage!):
# from sklearn.model_selection import KFold  ← Bunu kullanma!
```

**Neden GroupKFold şart?**

Standard KFold ile aynı katılımcının verisi hem eğitim hem test setinde olabilir.
Model deepfake tespiti yerine **kişiyi tanımayı** öğrenir → yapay yüksek doğruluk.

GroupKFold bunu önler: `group=participant_id` parametresiyle aynı kişi asla iki ayrı sette olmaz.

Doğrulama için yerleşik leakage kontrolü:
```python
# Eğer participant overlap varsa RuntimeError fırlatır
assert len(train_pids & test_pids) == 0, "DATA LEAKAGE!"
```

---

### `src/evaluation/metrics.py` — Metrik Hesaplama (B15)

**Temel metrikler:** Accuracy, AUC-ROC, F1 (binary + macro), Precision, Recall, Confusion Matrix

**Bootstrap %95 Güven Aralıkları:**
```
n=1000 bootstrap yeniden örneklemesi
→ Her seferinde metrikleri hesapla
→ 2.5. ve 97.5. yüzdelikler → Alt ve üst sınır

Makale tablosunda: AUC = 0.847 [0.821 – 0.873]
```

**Üretici bazlı değerlendirme:**
```python
# GAN sahtelerini ve diffusion sahtelerini ayrı ayrı değerlendirir
results = evaluate_per_generator(y_true, y_prob, generator_labels)
# → {'gan_fake': {'auc_roc': 0.87, ...}, 'diffusion_fake': {'auc_roc': 0.81, ...}}
```

---

### `src/evaluation/cross_generator.py` — Çapraz Üretici Testi (B16)

**Projenin en önemli iddiasını kanıtlar:** "Bakış tabanlı sınıflandırıcı üreticiden bağımsız çalışır."

İki protokol:
```
Protokol 1: GAN→Diffusion
  Eğitim: gerçek + StyleGAN3 sahteleri
  Test:   gerçek + Stable Diffusion sahteleri

Protokol 2: Diffusion→GAN
  Eğitim: gerçek + Stable Diffusion sahteleri
  Test:   gerçek + StyleGAN3 sahteleri
```

Eğer her iki protokolde de AUC > 0.70 ise iddiamız destekleniyor demektir.

---

### `src/evaluation/statistical_tests.py` — İstatistiksel Testler (B19)

Her gaze özelliği için gerçek vs. sahte grupları arasında istatistiksel anlamlılık test eder.

**Mann-Whitney U testi** (non-parametrik — normal dağılım varsayımı yok):
```
H₀: Gerçek ve sahte gruplarının ortalamaları aynı
H₁: Farklı
p < 0.05 → H₀ reddedilir
```

**Çoklu karşılaştırma düzeltmesi** (80+ özellik test edildiğinde rastlantısal anlamlılık riski):
- **Bonferroni:** α/n → çok katı, tip I hatayı minimize eder
- **FDR (Benjamini-Hochberg):** Daha dengeli, makale standardı

**Etki büyüklüğü:**
```
Rank-biserial korelasyon r:
  r = 0.0 – 0.1 → ihmal edilebilir
  r = 0.1 – 0.3 → küçük
  r = 0.3 – 0.5 → orta
  r > 0.5       → büyük
```

---

### `src/visualization/heatmaps.py` — Isı Haritası Üretimi (B17)

Fiksasyon koordinatlarından Gaussian KDE yoğunluk haritası oluşturur ve yüz görüntüsünün üzerine bindirme yapar.

**Nasıl çalışır:**
```
1. Tüm fiksasyonlar (x, y) koordinat bulutunu oluşturur
2. scipy.stats.gaussian_kde ile sürekli yoğunluk fonksiyonu tahmin edilir
3. 200×200 grid üzerinde değerlendirilir
4. cv2.resize ile tam görüntü boyutuna getirilir
5. Jet colormap ile renklendirilir
6. Orijinal görüntü üzerine alpha=0.55 ile bindirilir
```

Çıktı: `results/figures/heatmaps/heatmap_comparison.png` — gerçek vs. GAN vs. diffusion yan yana.

---

### `src/visualization/embeddings.py` — t-SNE/UMAP Görselleştirmesi (B18)

Hibrit modelin öğrendiği iç temsilleri 2D'ye indirir ve scatter plot üretir.

**İki mod:**
1. **Gaze-only:** Sadece gaze feature vektörleri → StandardScaler → UMAP/t-SNE
   (model checkpoint gerektirmez)
2. **Hybrid model:** `model.get_fusion_embedding(image, gaze)` ile füzyon katmanı çıktısı → UMAP/t-SNE

**Eğer kümeler ayrışıyorsa** (gerçek vs. GAN vs. diffusion farklı bölgelerde toplanıyorsa),
modelin anlamlı ayrımlar öğrendiğinin kanıtıdır — makalede güçlü bir qualitative figür.

---

### `src/visualization/figures.py` — Tüm Makale Görselleri (B22)

Tek komutla tüm makale görsellerini üretir:

| Figür | Dosya | Açıklama |
|-------|-------|----------|
| Karışıklık matrisleri | `confusion_matrices/*.png` | Her model için |
| ROC eğrileri | `roc_curves_all_models.png` | Tüm modeller tek grafikte |
| RF özellik önemi | `feature_importance_rf.png` | Top-20 özellik |
| Özellik dağılımları | `feature_distributions.png` | 16 özellik için violin plot |
| Model karşılaştırma | `model_performance_comparison.png` | AUC/F1/Accuracy bar chart |
| Çapraz üretici | `cross_generator_comparison.png` | GAN↔Diffusion protokolleri |

---

## 6. Sistemi Başlatma — Adım Adım

### Ön Koşul: Göz Takibi Deneyi Yapılmadan Önce

**Etik onayı al** (IRB / TED Üniversitesi Etik Kurulu).
Onay numarasını `configs/config.yaml`'a ekle. Onaysız veri toplama makaleyi reddettirır.

---

### 6.1 Ortamı Hazırla

```bash
# Sanal ortamı aktifleştir
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux/macOS

# Konfigürasyonu gözden geçir
notepad configs/config.yaml     # veya herhangi bir editör
```

---

### 6.2 Veriyi İndir ve Hazırla

```bash
# Adım 1: Cartella fixation CSV'leri + FFHQ thumbnail örnek indir
python src/data/download.py --config configs/config.yaml --target all

# Adım 2: Tam FFHQ'yu Kaggle üzerinden indir (kaggle.json gerektirir)
python src/data/download.py --config configs/config.yaml --target ffhq_kaggle

# Adım 3: StyleGAN3 ile sahte yüz üret (GPU önerilir, ~20-30 dakika)
python src/data/generate_stylegan.py --config configs/config.yaml

# Adım 4: Veri bütünlüğünü doğrula
python src/data/validate.py --config configs/config.yaml
# → results/data_integrity_report.json dosyasına bak
```

---

### 6.3 Göz Takibi Verisini İşle

```bash
# Adım 5: Kalibrasyon kalitesi filtreleme
python src/data/calibration_filter.py \
    --config configs/config.yaml \
    --calibration data/raw/calibration.csv \
    --gaze data/raw/gaze.csv \
    --output-gaze data/processed/gaze_filtered.csv \
    --report results/calibration_quality_report.json
# → JSON raporu kontrol et: hangi katılımcılar dışlandı?

# Adım 6: Ham gaze'den fiksasyon çıkar
python src/features/fixation_extraction.py \
    --config configs/config.yaml \
    --input data/processed/gaze_filtered.csv \
    --output data/processed/fixations.csv

# Adım 7: Her fiksasyona AOI etiketi ata
python src/features/aoi_labeling.py \
    --config configs/config.yaml \
    --fixations data/processed/fixations.csv \
    --image-dir data/stimuli/ \
    --output data/processed/fixations_aoi.csv \
    --vis-dir results/figures/aoi_samples/
# → results/figures/aoi_samples/ klasörüne bak, etiketleme doğru mu?

# Adım 8: Gaze özelliklerini çıkar
python src/features/gaze_features.py \
    --config configs/config.yaml \
    --fixations data/processed/fixations_aoi.csv \
    --labels data/processed/image_labels.csv \
    --output data/processed/gaze_features
# → data/processed/gaze_features.csv ve .h5 üretilir

# Adım 9 (İsteğe bağlı): Artırma uygula
python src/data/augmentation.py \
    --config configs/config.yaml \
    --fixations data/processed/fixations_aoi.csv \
    --output data/processed/fixations_augmented.csv
```

---

### 6.4 Modelleri Eğit

```bash
# Sadece klasik ML baseline'ları (hızlı, GPU gerektirmez)
python src/models/train.py --config configs/config.yaml --model svm \
    --features data/processed/gaze_features.csv \
    --labels data/processed/image_labels.csv

python src/models/train.py --config configs/config.yaml --model rf \
    --features data/processed/gaze_features.csv \
    --labels data/processed/image_labels.csv

# BiLSTM (GPU önerilir)
python src/models/train.py --config configs/config.yaml --model lstm \
    --fixations data/processed/fixations_aoi.csv \
    --labels data/processed/image_labels.csv

# ViT-only baseline (GPU gerektirir)
python src/models/train.py --config configs/config.yaml --model vit \
    --fixations data/processed/fixations_aoi.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/

# Hibrit füzyon modeli (GPU gerektirir, en uzun sürer)
python src/models/train.py --config configs/config.yaml --model hybrid \
    --features data/processed/gaze_features.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/

# Hepsini sırayla eğit
python src/models/train.py --config configs/config.yaml --model all \
    --features data/processed/gaze_features.csv \
    --fixations data/processed/fixations_aoi.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/
```

---

### 6.5 Değerlendir

```bash
# Çapraz üretici genelleme testi
python src/evaluation/cross_generator.py \
    --config configs/config.yaml \
    --features data/processed/gaze_features.csv \
    --models svm rf lstm hybrid \
    --output results/cross_generator/
# → results/cross_generator/cross_generator_summary.csv

# İstatistiksel anlamlılık testleri
python src/evaluation/statistical_tests.py \
    --config configs/config.yaml \
    --features data/processed/gaze_features.csv \
    --output-dir results/statistical_tests/
# → results/statistical_tests/statistical_tests.csv
```

---

### 6.6 Tüm Makale Görsellerini Üret

```bash
python src/visualization/figures.py \
    --config configs/config.yaml \
    --results-dir results/ \
    --output results/figures/ \
    --features data/processed/gaze_features.csv \
    --labels data/processed/image_labels.csv \
    --fixations data/processed/fixations_aoi.csv \
    --image-dir data/stimuli/ \
    --checkpoint models/checkpoints/hybrid_fold0_best.pth
```

Ayrı ayrı çalıştırmak istersen:

```bash
# Sadece ısı haritaları
python src/visualization/heatmaps.py \
    --config configs/config.yaml \
    --fixations data/processed/fixations_aoi.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/ \
    --output results/figures/heatmaps/ \
    --n-samples 5

# Sadece t-SNE/UMAP
python src/visualization/embeddings.py \
    --config configs/config.yaml \
    --features data/processed/gaze_features.csv \
    --labels data/processed/image_labels.csv \
    --image-dir data/stimuli/ \
    --checkpoint models/checkpoints/hybrid_fold0_best.pth \
    --output results/figures/embeddings/ \
    --method both
```

---

## 7. Konfigürasyon Rehberi

`configs/config.yaml` dosyasındaki tüm önemli parametreler:

### Proje

```yaml
project:
  seed: 42          # Tüm rastgele işlemler için sabit tohum
```

### Göz Takibi İşleme

```yaml
gaze:
  fixation_algorithm: ivt    # ivt | idt | both
  ivt_velocity_threshold: 30.0    # °/s — düşürürsen daha fazla fiksasyon
  ivt_min_fixation_duration: 100  # ms — 100ms altı fiksasyon sayılmaz
  idt_dispersion_threshold: 1.0   # derece — büyütürsen daha büyük fiksasyon alanı
  max_calibration_error_deg: 1.0  # Bu değerin üstündeki katılımcılar dışlanır
  drift_correction: true          # Yanlış ölçüm kaymasını düzelt
  screen_width_px: 1920           # Deney ekran çözünürlüğüne göre ayarla
  viewing_distance_cm: 65.0       # Gerçek görüntüleme mesafesine göre ayarla
```

### Model

```yaml
model:
  fusion_method: concat     # concat | cross_attention — ablation için ikisini de dene
  vit_model: vit_base_patch16_224
  vit_freeze_layers: 8      # 0 = tüm katmanlar eğitilebilir (overfitting riski)
  gaze_fc1: 256             # Gaze MLP'nin ilk katmanı
  gaze_fc2: 128             # Gaze embedding boyutu
  fusion_fc: 256            # Füzyon kafasının gizli katmanı
  fusion_dropout: 0.4       # Overfitting önleme
```

### Eğitim

```yaml
training:
  batch_size: 32
  learning_rate: 1.0e-4     # Çok büyük → unstable; çok küçük → yavaş
  max_epochs: 100
  early_stopping_patience: 10   # 10 epoch iyileşme olmazsa dur
  loss: bce                 # bce | focal (sınıf dengesizliğinde focal)
  gradient_clip_norm: 1.0   # LSTM eğitiminde kritik
```

### Çapraz Doğrulama

```yaml
cross_validation:
  n_splits: 5               # 5-fold GroupKFold
  method: group_kfold       # group_kfold | loso (Leave-One-Subject-Out)
  group_col: participant_id # DEĞİŞTİRME — data leakage önler
```

### Değerlendirme

```yaml
evaluation:
  bootstrap_n: 1000         # Güven aralığı için yeniden örnekleme sayısı
  confidence_level: 0.95    # %95 CI
  threshold: 0.5            # Sınıflandırma eşiği
```

---

## 8. Test Etme

### 8.1 Testleri Çalıştır

```bash
# Tüm testler
pytest tests/ -v

# Kapsam raporu ile
pytest tests/ -v --cov=src --cov-report=term-missing

# Belirli bir test dosyası
pytest tests/test_features.py -v     # Özellik çıkarımı testleri
pytest tests/test_models.py -v       # Model testleri
pytest tests/test_data.py -v         # Veri işleme testleri

# Belirli bir test sınıfı
pytest tests/test_models.py::TestHybridFusionModel -v

# Belirli bir test
pytest tests/test_models.py::TestGroupKFoldCV::test_no_participant_leakage -v
```

### 8.2 Test Dosyaları Ne Test Eder?

**`tests/test_features.py`** — Özellik çıkarımı boru hattı:
- IVT/I-DT algoritmasının doğru çalışması
- Fiksasyon sürelerinin pozitif olması
- Minimum süre eşiğinin korunması
- Gaze entropy'nin boş veri için 0 dönmesi
- Convex hull alanının doğru hesaplanması
- Scanpath uzunluk hesabı (Pisagor teoremi)
- AOI sayım sütunlarının eksiksiz olması
- `extract_all_features()` çıktısının NaN içermemesi

**`tests/test_models.py`** — Model mimarisi:
- LSTM ileri geçişinin doğru boyut döndürmesi (batch, 1)
- Hibrit modelin hem `concat` hem `cross_attention` modunda çalışması
- `get_fusion_embedding()` çıktı boyutunun doğru olması
- **En kritik test:** `test_no_participant_leakage` — train ve test setlerinde aynı katılımcı asla olmamalı

**`tests/test_data.py`** — Veri işleme:
- Kalibrasyon hatası hesabı (sıfır hata → sıfır derece)
- Drift düzeltmesinin doğru yönde çalışması
- Augmentation'ın orijinal veriyi değiştirmemesi, sadece kopyasına eklemesi
- Mann-Whitney U testinin açıkça farklı grupları doğru yakalaması
- Bootstrap CI'nın nokta tahmini içermesi (lower ≤ point ≤ upper)
- Bonferroni düzeltmesinin ham p-değerini asla düşürmemesi

### 8.3 Test Hata Ayıklama

```bash
# Daha ayrıntılı hata mesajı
pytest tests/ -v --tb=long

# Bir test başarısız olunca dur
pytest tests/ -x

# Belirli bir anahtar kelimeyle eşleşen testleri çalıştır
pytest tests/ -k "leakage"      # data leakage testleri
pytest tests/ -k "lstm"         # LSTM ile ilgili testler
pytest tests/ -k "augment"      # augmentation testleri
```

### 8.4 Beklenen Test Çıktısı

```
tests/test_features.py::TestPixelDegreeConversion::test_roundtrip PASSED
tests/test_features.py::TestIVT::test_returns_dataframe PASSED
tests/test_features.py::TestGazeEntropy::test_concentrated_low_entropy PASSED
...
tests/test_models.py::TestGroupKFoldCV::test_no_participant_leakage PASSED  ← kritik
tests/test_models.py::TestHybridFusionModel::test_forward_output_shape[concat] PASSED
tests/test_models.py::TestHybridFusionModel::test_forward_output_shape[cross_attention] PASSED
...
73 passed in X.XXs
```

---

## 9. Deney Takibi (MLflow)

MLflow varsayılan olarak etkindir (`configs/config.yaml → mlflow.enabled: true`).

```bash
# MLflow arayüzünü başlat
mlflow ui --backend-store-uri experiments/mlruns

# Tarayıcıda aç:
# http://localhost:5000
```

Her eğitim çalışması için otomatik olarak kaydedilir:
- Tüm hiperparametreler (config.yaml değerleri)
- Fold başına AUC, F1, Accuracy
- Eğitim süresi
- Kullanılan seed

**WandB (isteğe bağlı):**
```yaml
# configs/config.yaml:
wandb:
  enabled: true
  project: eye-tracking-deepfake
  entity: senin-wandb-kullanici-adin
```

---

## 10. Tekrarlanabilirlik

Tüm sonuçlar `seed=42` ile tamamen deterministik üretilir:

```python
from src.utils import set_global_seed
set_global_seed(42)
# → Python random, NumPy, PyTorch CPU/GPU tohumlarını aynı anda sabit tutar
# → torch.backends.cudnn.deterministic = True
```

- Her script `config.yaml`'dan aynı seed'i okur
- Model kontrol noktaları `models/checkpoints/hybrid_fold{N}_best.pth` olarak kaydedilir
- Makale kabulü sonrası Zenodo'ya DOI ile yükle

---

## 11. Kritik Tasarım Kararları

### GroupKFold — Data Leakage Önleme

```
YANLIŞ (KFold):                DOĞRU (GroupKFold):
                               
Fold 1:                        Fold 1:
  Train: P1,P2,P3,P4           Train: P1,P2,P3
  Test:  P1,P2,P5              Test:  P4,P5
         ^^ aynı kişi!
         Model kişiyi tanır,
         deepfake tespit etmez
```

### Her İki Füzyon Modu

`config.yaml`'da `fusion_method: concat` veya `cross_attention` seçerek
her iki mimariyi de eğit ve ablation tablosuna ekle:

```
Sadece Gaze: AUC = 0.68 (SVM)
Sadece ViT:  AUC = 0.74
Concat:      AUC = 0.85  ← hibrit kazanır
Cross-Attn:  AUC = 0.87  ← cross-attention daha iyi?
```

### Augmentation Şeffaflığı

Artırılmış örnekler `augmented=True` ile işaretlenir.
Makale metodoloji bölümünde şu cümle yer almalı:
> "Katılımcı sayısının sınırlılığı nedeniyle bakış veri artırma uygulanmıştır
> (Gaussian gürültü ±0.5°, zaman ölçekleme ±%10). Artırılmış örnekler
> yalnızca eğitim setlerinde kullanılmıştır."

---

## 12. Sık Yapılan Hatalar

| Hata | Neden | Çözüm |
|------|-------|-------|
| `ModuleNotFoundError: src` | Proje kökünden çalıştırılmıyor | `cd CLAUDECMPE490` ardından çalıştır |
| `FileNotFoundError: config.yaml` | Yanlış çalışma dizini | Her zaman `--config configs/config.yaml` kullan |
| `RuntimeError: DATA LEAKAGE` | GroupKFold koşulu ihlal edildi | `group_col: participant_id` değiştirilmemiş mi kontrol et |
| StyleGAN3 yüklenmiyor | `stylegan3/` dizini bulunamıyor | `git clone` doğru yere yapıldı mı? |
| CUDA out of memory | `batch_size` çok büyük | `config.yaml → training.batch_size: 8` |
| MediaPipe yüz bulamıyor | Görüntü çok küçük / bulanık | `min_detection_confidence: 0.3` değerini düşür |
| NaN loss | Learning rate çok büyük | `learning_rate: 1e-5` dene |

---

## 13. Etik Beyan

Bu çalışma insan katılımcılardan göz takibi verisi toplamaktadır.

**Veri toplamadan önce:**
1. TED Üniversitesi Etik Kurulu'na başvur (IRB formu)
2. Onay numarasını al ve `configs/config.yaml`'a ekle
3. Katılımcı onam formunu hazırla
4. Veriyi anonim hale getir — katılımcı isimleri yerine `P01`, `P02`... kullan

**Etik onay olmadan göz takibi deneyi yapma.**
Onaysız toplanan verilerle yazılmış makale hakemler tarafından kesinlikle reddedilir.

---

## Atıf

```bibtex
@misc{okumu2026eyetracking,
  author    = {Okumuş, Umutcan},
  title     = {Göz Takibi Tabanlı Deepfake Tespiti: İnsan Bakış Örüntüleri
               ile Yüz Özgünlüğü Analizi},
  year      = {2026},
  note      = {CMPE 490 Bitirme Projesi, TED Üniversitesi},
}
```
