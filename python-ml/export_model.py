"""
=============================================================================
MODEL DIŞA AKTARMA MODÜLü (Export Model)
=============================================================================
Bu dosya ne yapar?
- En iyi modeli joblib formatında kaydeder
- Scaler (normalizasyon) nesnesini de kaydeder
- Feature isimlerini kaydeder
- Kaydedilen modeli test eder (doğru yüklendiğinden emin olmak için)

Neden dışa aktarıyoruz?
- Node.js API'si bu modeli yükleyip tahmin yapacak
- AWS Lambda fonksiyonu bu modeli kullanacak
- AWS S3'e yükleyeceğiz
=============================================================================
"""

import joblib
import numpy as np
import json
import os


def export_best_model(model, scaler, feature_names, model_name, output_dir='data'):
    """
    En iyi modeli ve gerekli bileşenleri dışa aktarır.
    
    Kaydedilen dosyalar:
    1. best_model.joblib - Eğitilmiş ML modeli
    2. scaler.joblib - StandardScaler (normalizasyon için)
    3. model_config.json - Model konfigürasyonu ve özellik isimleri
    
    Args:
        model: Eğitilmiş model
        scaler: StandardScaler nesnesi
        feature_names: Özellik isimleri listesi
        model_name: Model adı
        output_dir: Çıktı klasörü
    
    Returns:
        dict: Dosya yolları
    """
    print("\n" + "=" * 60)
    print("📦 MODEL DIŞA AKTARMA")
    print("=" * 60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Modeli kaydet
    model_path = os.path.join(output_dir, 'best_model.joblib')
    joblib.dump(model, model_path)
    model_size = os.path.getsize(model_path) / (1024 * 1024)  # MB
    print(f"   ✅ Model kaydedildi: {model_path} ({model_size:.2f} MB)")
    
    # 2. Scaler'ı kaydet
    scaler_path = os.path.join(output_dir, 'scaler.joblib')
    joblib.dump(scaler, scaler_path)
    print(f"   ✅ Scaler kaydedildi: {scaler_path}")
    
    # 3. Model konfigürasyonunu kaydet
    config = {
        'model_name': model_name,
        'feature_names': feature_names,
        'feature_count': len(feature_names),
        'model_file': 'best_model.joblib',
        'scaler_file': 'scaler.joblib',
        'target_column': 'MedHouseVal',
        'target_unit': '100.000 USD',
        'description': 'California Housing ev fiyat tahmin modeli'
    }
    
    config_path = os.path.join(output_dir, 'model_config.json')
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"   ✅ Konfigürasyon kaydedildi: {config_path}")
    
    return {
        'model_path': model_path,
        'scaler_path': scaler_path,
        'config_path': config_path
    }


def verify_exported_model(output_dir='data', sample_input=None):
    """
    Dışa aktarılan modeli yükleyip test eder.
    
    Bu adım önemli çünkü:
    - Modelin doğru kaydedildiğini doğrular
    - Node.js veya Lambda'nın modeli yükleyeceği süreci simüle eder
    - Tahmin yapabildiğinden emin olur
    
    Args:
        output_dir: Model dosyalarının bulunduğu klasör
        sample_input: Test için örnek girdi
    """
    print("\n" + "-" * 50)
    print("🔍 Model Doğrulama Testi")
    print("-" * 50)
    
    # Modeli yükle
    model = joblib.load(os.path.join(output_dir, 'best_model.joblib'))
    scaler = joblib.load(os.path.join(output_dir, 'scaler.joblib'))
    
    with open(os.path.join(output_dir, 'model_config.json'), 'r') as f:
        config = json.load(f)
    
    print(f"   ✅ Model yüklendi: {config['model_name']}")
    print(f"   ✅ Özellik sayısı: {config['feature_count']}")
    
    # Örnek tahmin yap
    if sample_input is not None:
        sample_scaled = scaler.transform(sample_input.reshape(1, -1))
        prediction = model.predict(sample_scaled)[0]
        price = prediction * 100_000
        print(f"   ✅ Örnek tahmin: ${price:,.0f}")
    else:
        # Rastgele örnek oluştur
        n_features = config['feature_count']
        random_input = np.random.randn(1, n_features)
        prediction = model.predict(random_input)[0]
        print(f"   ✅ Rastgele girdi ile tahmin başarılı: {prediction:.4f}")
    
    print(f"   ✅ Model doğrulama testi BAŞARILI!")
    
    return True


if __name__ == '__main__':
    print("Bu modül doğrudan çalıştırılamaz. main.py üzerinden çalıştırın.")
