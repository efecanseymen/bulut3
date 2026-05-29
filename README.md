# 🏠 BP3 - Akıllı Ev Fiyat Tahmini (Bulut Bilişim Projesi)

Bulut Bilişim Dersi kapsamında geliştirilen, **makine öğrenmesi** tabanlı ev fiyat tahmini uygulaması. Çoklu programlama dili (Python, Java, JavaScript, PHP) ve AWS bulut servisleri (S3, Lambda) kullanılarak **mikroservis mimarisi** ile tasarlanmıştır.

## 📊 Proje Özeti

| Özellik | Detay |
|---------|-------|
| **Veri Seti** | California Housing (20,640 kayıt, 12 özellik) |
| **En İyi Model** | Gradient Boosting Regressor (R² = 0.845) |
| **Platform** | Python + Java + Node.js + PHP + AWS |
| **Bulut Servisleri** | AWS S3 (depolama) + Lambda (serverless tahmin) |

## 🏗️ Mimari

```
Kullanıcı → Web Arayüzü (HTML/CSS/JS) → Node.js REST API → AWS Lambda → S3 (Model)
                                              ↓
                                        Python ML Model (Lokal yedek)
```

### Bileşenler

| Bileşen | Teknoloji | Görev |
|---------|-----------|-------|
| `python-ml/` | Python 3, Scikit-learn, TensorFlow | ML model eğitimi ve tahmin |
| `java-weka/` | Java 8, Weka 3.6 | Alternatif ML (karşılaştırma) |
| `nodejs-api/` | Node.js 24, Express.js | REST API + Web arayüzü |
| `php-admin/` | PHP | Admin panel (raporlama) |
| `aws-config/` | AWS SDK, Lambda, S3 | Bulut entegrasyonu |

## 🚀 Kurulum ve Çalıştırma

### Gereksinimler
- Python 3.10+
- Node.js 18+
- Java JDK 8+ (Weka için)
- AWS hesabı (opsiyonel)

### 1. Python ML Pipeline
```bash
cd python-ml
pip install -r requirements.txt
python main.py
```

### 2. Java Weka Servisi
```bash
cd java-weka
javac -source 1.8 -target 1.8 -cp "lib/weka-stable-3.6.14.jar" -d bin src/main/java/com/bulutbilisim/*.java
java -cp "bin;lib/weka-stable-3.6.14.jar" com.bulutbilisim.ModelComparator
```

### 3. Node.js API & Web Arayüzü
```bash
cd nodejs-api
npm install
# .env dosyasını düzenle (AWS anahtarları)
npm start
# http://localhost:3000 adresini aç
```

### 4. PHP Admin Panel
```bash
cd php-admin
php -S localhost:8080
# http://localhost:8080 adresini aç (Node.js sunucusu çalışırken)
```

## 🧠 Eğitilen Modeller

### Python (Scikit-learn + TensorFlow)
| Model | R² | MAE ($) | RMSE ($) |
|-------|-----|---------|----------|
| **Gradient Boosting** ⭐ | 0.8457 | $29,699 | $44,968 |
| Random Forest | 0.8124 | $31,994 | $49,582 |
| Deep Learning (Keras) | ~0.80 | ~$33,000 | ~$50,000 |
| Linear Regression | 0.6521 | $48,588 | $67,516 |

### Java (Weka 3.6)
| Model | R² | MAE ($) | RMSE ($) |
|-------|-----|---------|----------|
| **M5P (Model Tree)** ⭐ | 0.7520 | $34,580 | $50,890 |
| REPTree | 0.7674 | $37,510 | $55,220 |
| Linear Regression | 0.6382 | $49,780 | $68,890 |

## ☁️ AWS Entegrasyonu

- **S3 Bucket:** `bp3-ml-models` (eu-north-1 Stockholm)
  - Eğitilmiş model dosyaları (best_model.joblib, scaler.joblib)
  - Metadata ve metrik dosyaları
- **Lambda:** `bp3-predict` - Serverless tahmin fonksiyonu
  - S3'ten model yükler → tahmin yapar → sonuç döner
  - Cold/warm start optimizasyonu

## 📁 API Endpoint'leri

| Endpoint | Method | Açıklama |
|----------|--------|----------|
| `/api/predict` | POST | Ev fiyat tahmini (Lambda → Lokal fallback) |
| `/api/predict/local` | POST | Sadece lokal Python model |
| `/api/predict/lambda` | POST | Sadece AWS Lambda |
| `/api/data/stats` | GET | Veri seti istatistikleri |
| `/api/data/models/compare` | GET | Model karşılaştırma |
| `/api/aws/status` | GET | AWS bağlantı durumu |
| `/api/aws/s3` | GET | S3 dosya listesi |
| `/api/aws/upload` | POST | S3'e model yükleme |

## 📂 Proje Yapısı

```
bp3/
├── python-ml/                  # Python ML Pipeline
│   ├── data_preprocessing.py   # Veri ön işleme
│   ├── model_training.py       # Scikit-learn modelleri
│   ├── deep_learning_model.py  # TensorFlow/Keras
│   ├── model_evaluation.py     # Performans değerlendirme
│   ├── export_model.py         # Model dışa aktarma
│   ├── predict_single.py       # Tek tahmin (API entegrasyonu)
│   ├── visualizations.py       # Grafikler
│   └── data/                   # Veri + eğitilmiş modeller
│
├── java-weka/                  # Java Weka ML Servisi
│   ├── src/.../DataConverter.java
│   ├── src/.../WekaModelTrainer.java
│   └── src/.../ModelComparator.java
│
├── nodejs-api/                 # Node.js REST API + Web
│   ├── server.js               # Express sunucu
│   ├── routes/                 # API endpoint'leri
│   ├── services/               # AWS + ML servisleri
│   └── public/                 # Web arayüzü (HTML/CSS/JS)
│
├── php-admin/                  # PHP Admin Panel
│   └── index.php               # Raporlama dashboard
│
├── aws-config/                 # AWS Yapılandırma
│   ├── lambda/predict_handler.py
│   └── LAMBDA_SETUP.md
│
└── README.md
```

## 👤 Geliştirici

Bulut Bilişim Dersi - Proje 3

## 📄 Lisans

MIT License
