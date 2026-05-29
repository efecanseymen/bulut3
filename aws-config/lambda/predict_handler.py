"""
=============================================================================
AWS LAMBDA TAHMİN FONKSİYONU (Predict Handler)
=============================================================================
Bu dosya ne yapar?
- AWS Lambda üzerinde çalışan serverless (sunucusuz) bir fonksiyon
- S3 bucket'tan eğitilmiş ML modelini indirir
- Gelen ev özelliklerini alır ve fiyat tahmini yapar
- Sonucu JSON olarak döner

Lambda nedir?
- AWS'nin sunucusuz bilgi işlem servisi
- Sadece çağrıldığında çalışır, boşta durduğunda ücret ödemezsin
- Otomatik ölçeklenir: 1 istek de gelse 1000 istek de gelse halleder
- Maksimum çalışma süresi: 15 dakika (bu proje için fazlasıyla yeterli)

Nasıl çalışır?
1. Kullanıcı web arayüzünden ev bilgilerini girer
2. Node.js API bu bilgileri Lambda'ya gönderir
3. Lambda, S3'ten modeli yükler
4. Model ile tahmin yapar
5. Sonucu JSON olarak geri döner

Bu dosyayı AWS Lambda'ya yükleyeceğiz (zip olarak)
=============================================================================
"""

import json
import os
import pickle
import tempfile
import traceback

# AWS SDK - Lambda ortamında otomatik olarak kurulu gelir
import boto3

# ML kütüphaneleri - Lambda Layer olarak eklenecek
import numpy as np

# --- Global değişkenler (Cold start optimizasyonu) ---
# Lambda ilk çağrıldığında modeli yükler ve bellekte tutar
# Sonraki çağrılarda tekrar yüklemez (warm start)
model = None
scaler = None
feature_names = None

# S3 yapılandırması - ortam değişkenlerinden okunur
S3_BUCKET = os.environ.get('S3_BUCKET', 'bp3-ml-models')
S3_MODEL_KEY = os.environ.get('S3_MODEL_KEY', 'best_model.joblib')
S3_SCALER_KEY = os.environ.get('S3_SCALER_KEY', 'scaler.joblib')
S3_METADATA_KEY = os.environ.get('S3_METADATA_KEY', 'metadata.json')


def load_model_from_s3():
    """
    S3 bucket'tan ML modelini, scaler'ı ve metadata'yı indirir.
    
    Cold Start vs Warm Start:
    - Cold Start: Lambda ilk kez çağrıldığında model S3'ten indirilir (~2-3 sn)
    - Warm Start: Model bellekte tutulur, tekrar indirmeye gerek yok (~50ms)
    
    Bu yüzden model'i global değişkende saklıyoruz!
    """
    global model, scaler, feature_names
    
    if model is not None:
        # Model zaten yüklü (warm start)
        print("Model zaten bellekte, tekrar yuklenmiyor (warm start)")
        return
    
    print("Model S3'ten yukleniyor (cold start)...")
    
    s3_client = boto3.client('s3')
    
    try:
        # joblib ile kaydedilmiş modeli yüklemek için
        import joblib
        
        # Model dosyasını geçici dizine indir
        tmp_model = os.path.join(tempfile.gettempdir(), 'model.joblib')
        tmp_scaler = os.path.join(tempfile.gettempdir(), 'scaler.joblib')
        tmp_metadata = os.path.join(tempfile.gettempdir(), 'metadata.json')
        
        # S3'ten indir
        s3_client.download_file(S3_BUCKET, S3_MODEL_KEY, tmp_model)
        print(f"  Model indirildi: s3://{S3_BUCKET}/{S3_MODEL_KEY}")
        
        s3_client.download_file(S3_BUCKET, S3_SCALER_KEY, tmp_scaler)
        print(f"  Scaler indirildi: s3://{S3_BUCKET}/{S3_SCALER_KEY}")
        
        s3_client.download_file(S3_BUCKET, S3_METADATA_KEY, tmp_metadata)
        print(f"  Metadata indirildi: s3://{S3_BUCKET}/{S3_METADATA_KEY}")
        
        # Dosyaları yükle
        model = joblib.load(tmp_model)
        scaler = joblib.load(tmp_scaler)
        
        with open(tmp_metadata, 'r') as f:
            metadata = json.load(f)
            feature_names = metadata.get('feature_names', [])
        
        print(f"  Model yuklendi! Ozellik sayisi: {len(feature_names)}")
        print(f"  Ozellikler: {feature_names}")
        
    except Exception as e:
        print(f"  HATA: Model yuklenemedi - {str(e)}")
        traceback.print_exc()
        raise e


def validate_input(body):
    """
    Gelen veriyi doğrular.
    
    Beklenen format:
    {
        "MedInc": 3.5,        # Medyan gelir (10.000$ cinsinden)
        "HouseAge": 25,       # Ev yaşı (yıl)
        "AveRooms": 5.2,      # Ortalama oda sayısı
        "AveBedrms": 1.1,     # Ortalama yatak odası sayısı
        "Population": 1200,   # Nüfus
        "AveOccup": 3.0,      # Ortalama hane büyüklüğü
        "Latitude": 37.5,     # Enlem
        "Longitude": -122.2   # Boylam
    }
    """
    required_base_features = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                              'Population', 'AveOccup', 'Latitude', 'Longitude']
    
    missing = [f for f in required_base_features if f not in body]
    if missing:
        return False, f"Eksik ozellikler: {', '.join(missing)}"
    
    # Sayısal değer kontrolü
    for f in required_base_features:
        try:
            float(body[f])
        except (ValueError, TypeError):
            return False, f"'{f}' sayisal bir deger olmali, gelen: {body[f]}"
    
    return True, "OK"


def engineer_features(raw_features):
    """
    Ham özelliklerden türetilmiş özellikler oluşturur.
    
    Python ML pipeline'ında yaptığımız Feature Engineering'in aynısı:
    - BedroomRatio = AveBedrms / AveRooms
    - RoomsPerPerson = AveRooms / AveOccup
    - PopulationLog = log(Population)
    - DistToSF = sqrt((Lat - 37.78)² + (Lon - (-122.42))²)
    
    Bu adım kritik! Eğer eğitim sırasında bu özellikleri kullandıysak,
    tahmin sırasında da aynı dönüşümleri uygulamalıyız.
    """
    import math
    
    features = dict(raw_features)  # Kopyala
    
    # Türetilmiş özellikler
    features['BedroomRatio'] = features['AveBedrms'] / max(features['AveRooms'], 0.001)
    features['RoomsPerPerson'] = features['AveRooms'] / max(features['AveOccup'], 0.001)
    features['PopulationLog'] = math.log(max(features['Population'], 1))
    
    # San Francisco'ya uzaklık (Euclidean)
    sf_lat, sf_lon = 37.78, -122.42
    features['DistToSF'] = math.sqrt(
        (features['Latitude'] - sf_lat) ** 2 + 
        (features['Longitude'] - sf_lon) ** 2
    )
    
    return features


def lambda_handler(event, context):
    """
    AWS Lambda ana giriş noktası (entry point).
    
    Bu fonksiyon Lambda çağrıldığında otomatik olarak çalışır.
    
    Parametreler:
    - event: Gelen istek verisi (API Gateway'den gelir)
        - event['body']: JSON string olarak ev özellikleri
    - context: Lambda çalışma ortamı bilgileri
        - context.function_name: Fonksiyon adı
        - context.memory_limit_in_mb: Bellek limiti
        - context.get_remaining_time_in_millis(): Kalan süre
    
    Returns:
        API Gateway uyumlu yanıt (statusCode, headers, body)
    """
    print("=== Lambda Tahmin Fonksiyonu Cagrildi ===")
    
    try:
        # 1. Modeli yükle (ilk çağrıda S3'ten, sonrasında bellekten)
        load_model_from_s3()
        
        # 2. Gelen veriyi parse et
        if isinstance(event.get('body'), str):
            body = json.loads(event['body'])
        elif isinstance(event.get('body'), dict):
            body = event['body']
        else:
            # Doğrudan test çağrısı
            body = event
        
        print(f"Gelen veri: {json.dumps(body, indent=2)}")
        
        # 3. Veriyi doğrula
        is_valid, message = validate_input(body)
        if not is_valid:
            return {
                'statusCode': 400,
                'headers': {
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*'
                },
                'body': json.dumps({
                    'error': message,
                    'status': 'VALIDATION_ERROR'
                })
            }
        
        # 4. Sayısal değerlere çevir
        raw = {
            'MedInc': float(body['MedInc']),
            'HouseAge': float(body['HouseAge']),
            'AveRooms': float(body['AveRooms']),
            'AveBedrms': float(body['AveBedrms']),
            'Population': float(body['Population']),
            'AveOccup': float(body['AveOccup']),
            'Latitude': float(body['Latitude']),
            'Longitude': float(body['Longitude'])
        }
        
        # 5. Feature engineering
        engineered = engineer_features(raw)
        
        # 6. Özellikleri doğru sırayla diziye dönüştür
        feature_vector = [engineered.get(f, 0.0) for f in feature_names]
        X = np.array([feature_vector])
        
        print(f"Feature vector: {feature_vector}")
        
        # 7. Scaler ile normalize et (eğitim sırasındaki aynı dönüşüm)
        X_scaled = scaler.transform(X)
        
        # 8. Tahmin yap!
        prediction = model.predict(X_scaled)[0]
        
        # Fiyat 100.000$ biriminde → gerçek fiyata çevir
        price_dollars = prediction * 100000
        
        print(f"Tahmin: {prediction:.4f} (${price_dollars:,.0f})")
        
        # 9. Sonucu döndür
        result = {
            'status': 'SUCCESS',
            'prediction': {
                'raw_value': round(float(prediction), 4),
                'price_usd': round(float(price_dollars), 2),
                'price_formatted': f"${price_dollars:,.0f}",
                'unit': '100k USD (California Housing scale)'
            },
            'input_features': raw,
            'engineered_features': {
                'BedroomRatio': round(engineered['BedroomRatio'], 4),
                'RoomsPerPerson': round(engineered['RoomsPerPerson'], 4),
                'PopulationLog': round(engineered['PopulationLog'], 4),
                'DistToSF': round(engineered['DistToSF'], 4)
            },
            'model_info': {
                'name': 'Gradient Boosting Regressor',
                'platform': 'Python/Scikit-learn',
                'deployed_on': 'AWS Lambda'
            }
        }
        
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*',
                'Access-Control-Allow-Methods': 'POST, OPTIONS',
                'Access-Control-Allow-Headers': 'Content-Type'
            },
            'body': json.dumps(result, ensure_ascii=False)
        }
        
    except Exception as e:
        print(f"HATA: {str(e)}")
        traceback.print_exc()
        
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'error': str(e),
                'status': 'SERVER_ERROR'
            })
        }


# --- Lokal test için ---
if __name__ == '__main__':
    # Lambda olmadan lokalde test et
    test_event = {
        'body': json.dumps({
            'MedInc': 3.5,
            'HouseAge': 25,
            'AveRooms': 5.2,
            'AveBedrms': 1.1,
            'Population': 1200,
            'AveOccup': 3.0,
            'Latitude': 37.5,
            'Longitude': -122.2
        })
    }
    
    result = lambda_handler(test_event, None)
    print("\n=== SONUC ===")
    print(json.dumps(json.loads(result['body']), indent=2, ensure_ascii=False))
