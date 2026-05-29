# AWS Lambda Fonksiyonu Kurulum Rehberi

## Adım 1: Lambda Fonksiyonu Oluştur

1. **https://console.aws.amazon.com/lambda** adresine git
2. **"Create function"** butonuna tıkla
3. **"Author from scratch"** seç
4. Ayarlar:
   - **Function name:** `bp3-predict`
   - **Runtime:** `Python 3.12`
   - **Architecture:** `x86_64`
   - **Execution role:** "Create a new role with basic Lambda permissions"
5. **"Create function"** butonuna tıkla

## Adım 2: Lambda'ya S3 Erişim İzni Ver

1. Lambda fonksiyonun sayfasında **"Configuration"** sekmesine geç
2. Sol menüden **"Permissions"** tıkla
3. **"Role name"** linkine tıkla (IAM'e yönlendirecek)
4. **"Add permissions" → "Attach policies"**
5. **"AmazonS3ReadOnlyAccess"** politikasını bul ve ekle
6. Kaydet

## Adım 3: Kodu Yükle

1. Lambda fonksiyonunun **"Code"** sekmesine git
2. `lambda_function.py` dosyasının içeriğini sil
3. `bp3/aws-config/lambda/predict_handler.py` dosyasının içeriğini yapıştır
4. **Dosya adını** `lambda_function.py` olarak değiştir
5. Handler'ı ayarla: **Runtime settings → Edit → Handler:** `lambda_function.lambda_handler`
6. **"Deploy"** butonuna tıkla

## Adım 4: Ortam Değişkenleri

1. **"Configuration" → "Environment variables" → "Edit"**
2. Şu değişkenleri ekle:
   - `S3_BUCKET` = `bp3-ml-models`
   - `S3_MODEL_KEY` = `best_model.joblib`
   - `S3_SCALER_KEY` = `scaler.joblib`
   - `S3_METADATA_KEY` = `metadata.json`
3. Kaydet

## Adım 5: Lambda Layer (ML Kütüphaneleri)

Lambda'da scikit-learn ve joblib kullanabilmek için Layer eklemek gerekir:

1. **Lambda → Layers → "Create layer"**
2. Hazır ARN kullan (Stockholm eu-north-1 için):
   ```
   arn:aws:lambda:eu-north-1:336392948345:layer:AWSSDKPandas-Python312:16
   ```
3. Lambda fonksiyonunda **"Layers" → "Add a layer" → "Specify ARN"**
4. Yukarıdaki ARN'yi yapıştır ve ekle

## Adım 6: Bellek ve Zaman Aşımı

1. **"Configuration" → "General configuration" → "Edit"**
2. **Memory:** `512 MB` (model yükleme için gerekli)
3. **Timeout:** `30 seconds`
4. Kaydet

## Adım 7: Test Et

1. **"Test"** sekmesine tıkla
2. Test event oluştur:
```json
{
    "body": "{\"MedInc\": 3.5, \"HouseAge\": 25, \"AveRooms\": 5.2, \"AveBedrms\": 1.1, \"Population\": 1200, \"AveOccup\": 3.0, \"Latitude\": 37.5, \"Longitude\": -122.2}"
}
```
3. **"Test"** butonuna tıkla
4. Sonuçta `"price_formatted": "$247,479"` gibi bir değer görmelisin

## Adım 8: API Gateway (Opsiyonel)

Lambda'yı HTTP üzerinden erişilebilir yapmak için:

1. **Lambda → "Add trigger" → "API Gateway"**
2. **"Create new API" → "HTTP API"**
3. **Security:** "Open"
4. Oluştur
5. Sana bir URL verecek (örn: `https://xxxxx.execute-api.eu-north-1.amazonaws.com/default/bp3-predict`)

> **NOT:** Projemizde Node.js API zaten lokal tahmin yapabiliyor. Lambda opsiyonel olarak
> bulut üzerinden tahmin yapmak için eklenmiştir. Projenin çalışması için Lambda şart değildir.
