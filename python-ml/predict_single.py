"""
=============================================================================
TEK TAHMİN SCRİPTİ (Single Prediction)
=============================================================================
Bu dosya ne yapar?
- Komut satırından JSON olarak ev özelliklerini alır
- Eğitilmiş modeli yükler
- Feature engineering uygular
- Scaler ile normalize eder
- Tahmin yapar ve sonucu JSON olarak döner

Node.js API bu scripti child_process ile çalıştırarak lokal tahmin yapar.
Lambda kurulmadan önce veya yedek olarak kullanılır.

Kullanım:
    python predict_single.py '{"MedInc": 3.5, "HouseAge": 25, ...}'
=============================================================================
"""

import sys
import json
import os
import math
import numpy as np
import joblib


def load_model_and_scaler():
    """Eğitilmiş modeli ve scaler'ı yükler."""
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    
    model_path = os.path.join(data_dir, 'best_model.joblib')
    scaler_path = os.path.join(data_dir, 'scaler.joblib')
    metadata_path = os.path.join(data_dir, 'metadata.json')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler dosyasi bulunamadi: {scaler_path}")
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    return model, scaler, metadata['feature_names']


def engineer_features(raw):
    """Ham özelliklerden türetilmiş özellikler oluşturur."""
    features = dict(raw)
    
    features['BedroomRatio'] = features['AveBedrms'] / max(features['AveRooms'], 0.001)
    features['RoomsPerPerson'] = features['AveRooms'] / max(features['AveOccup'], 0.001)
    features['PopulationLog'] = math.log(max(features['Population'], 1))
    
    # San Francisco'ya uzaklık
    sf_lat, sf_lon = 37.78, -122.42
    features['DistToSF'] = math.sqrt(
        (features['Latitude'] - sf_lat) ** 2 + 
        (features['Longitude'] - sf_lon) ** 2
    )
    
    return features


def predict(features_json):
    """Tahmin yapar ve sonucu JSON olarak döner."""
    # Girdiyi parse et
    raw = json.loads(features_json) if isinstance(features_json, str) else features_json
    
    # Model ve scaler yükle
    model, scaler, feature_names = load_model_and_scaler()
    
    # Feature engineering
    engineered = engineer_features(raw)
    
    # Özellik vektörü oluştur (doğru sırada)
    feature_vector = [engineered.get(f, 0.0) for f in feature_names]
    X = np.array([feature_vector])
    
    # Normalize et
    X_scaled = scaler.transform(X)
    
    # Tahmin yap
    prediction = float(model.predict(X_scaled)[0])
    price_dollars = prediction * 100000
    
    result = {
        'status': 'SUCCESS',
        'prediction': {
            'raw_value': round(prediction, 4),
            'price_usd': round(price_dollars, 2),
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
            'deployed_on': 'Local'
        }
    }
    
    return result


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(json.dumps({
            'error': 'Ozellikler JSON olarak verilmeli',
            'usage': 'python predict_single.py \'{"MedInc": 3.5, ...}\''
        }))
        sys.exit(1)
    
    try:
        result = predict(sys.argv[1])
        print(json.dumps(result, ensure_ascii=False))
    except Exception as e:
        print(json.dumps({
            'error': str(e),
            'status': 'ERROR'
        }))
        sys.exit(1)
