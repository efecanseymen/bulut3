"""
=============================================================================
DERİN ÖĞRENME MODELİ (Deep Learning Model) - TensorFlow/Keras
=============================================================================
Bu dosya ne yapar?
- TensorFlow/Keras ile yapay sinir ağı (Neural Network) modeli oluşturur
- Modeli eğitir ve performansını değerlendirir
- Eğitim sürecini görselleştirir (loss grafikleri)

Yapay Sinir Ağı nedir?
- İnsan beynindeki nöronlardan esinlenen bir model
- Katmanlar (layers) halinde düzenlenmiş nöronlar
- Her katman veriyi dönüştürür ve bir sonraki katmana iletir
- Karmaşık, doğrusal olmayan ilişkileri öğrenebilir

Bu modelin mimarisi:
Input (12 özellik) → 128 nöron → 64 nöron → 32 nöron → 1 çıkış (fiyat)
=============================================================================
"""

import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # TensorFlow uyarılarını sustur

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import time
import json


def build_model(input_shape):
    """
    Yapay Sinir Ağı modelini oluşturur.
    
    Mimari detayları:
    - Input Layer: 12 özellik giriyor
    - Dense(128): 128 nöronlu tam bağlantılı katman
      → Her nöron tüm girdilerle bağlantılı
      → ReLU aktivasyonu: negatif değerleri 0 yapar, pozitif değerleri geçirir
    - BatchNormalization: Katmanlar arası normalizasyon
      → Eğitimi stabilize eder ve hızlandırır
    - Dropout(0.3): Rastgele %30 nöronunu kapatır
      → Overfitting'i (ezberlemeyi) önler
    - Dense(64): 64 nöronlu katman (daraltma)
    - Dense(32): 32 nöronlu katman (daha da daraltma)
    - Dense(1): Tek çıkış = ev fiyat tahmini
    
    Args:
        input_shape: Giriş boyutu (özellik sayısı)
    
    Returns:
        Derlenmiş Keras modeli
    """
    print("\n" + "-" * 50)
    print("🧠 Yapay Sinir Ağı Mimarisi Oluşturuluyor...")
    print("-" * 50)
    
    model = keras.Sequential([
        # Giriş katmanı
        layers.Input(shape=(input_shape,)),
        
        # 1. Gizli Katman: 128 nöron
        layers.Dense(128, activation='relu', name='hidden_1'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),  # %30 dropout
        
        # 2. Gizli Katman: 64 nöron
        layers.Dense(64, activation='relu', name='hidden_2'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),  # %20 dropout
        
        # 3. Gizli Katman: 32 nöron
        layers.Dense(32, activation='relu', name='hidden_3'),
        layers.Dropout(0.1),  # %10 dropout
        
        # Çıkış Katmanı: 1 nöron (fiyat tahmini)
        layers.Dense(1, name='output')
    ])
    
    # Modeli derle (compile)
    # Optimizer: Adam - adaptif öğrenme oranı ile en popüler optimizer
    # Loss: MSE (Mean Squared Error) - regresyon için standart kayıp fonksiyonu
    # Metrics: MAE (Mean Absolute Error) - ortalama mutlak hata
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )
    
    # Model özetini yazdır
    print("\n📋 Model Özeti:")
    model.summary()
    
    # Toplam parametre sayısını göster
    total_params = model.count_params()
    print(f"\n   📊 Toplam öğrenilebilir parametre: {total_params:,}")
    print(f"   💡 Bu, modelin eğitim sırasında optimize edeceği değişken sayısı")
    
    return model


def train_deep_learning_model(X_train, y_train, X_test, y_test, epochs=100, batch_size=32):
    """
    Derin öğrenme modelini eğitir.
    
    Eğitim süreci:
    1. Veri batch'ler halinde modele verilir (32'şer kayıt)
    2. Her batch'te:
       - Forward pass: Veri modelden geçer, tahmin yapılır
       - Loss hesaplanır: Tahmin ile gerçek değer arasındaki fark
       - Backward pass: Hata geriye yayılır (backpropagation)
       - Ağırlıklar güncellenir: Hatayı azaltmak için
    3. Tüm veri 1 kez işlenince = 1 epoch
    4. Bu süreç 100 epoch tekrarlanır
    
    Callbacks (Geri çağırmalar):
    - EarlyStopping: Eğer model 15 epoch boyunca iyileşmezse dur
      → Gereksiz eğitimi önler, zamandan tasarruf
    - ReduceLROnPlateau: Eğer iyileşme yavaşlarsa öğrenme oranını düşür
      → İnce ayar yaparak daha iyi sonuç alır
    
    Args:
        X_train, y_train: Eğitim verisi
        X_test, y_test: Test verisi
        epochs: Maksimum epoch sayısı
        batch_size: Batch boyutu
    
    Returns:
        dict: Model ve eğitim sonuçları
    """
    print("\n" + "=" * 60)
    print("🚀 DERİN ÖĞRENME MODELİ EĞİTİMİ")
    print("=" * 60)
    
    # Modeli oluştur
    input_shape = X_train.shape[1]
    model = build_model(input_shape)
    
    # Callback'leri tanımla
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',      # Doğrulama kaybını izle
        patience=15,             # 15 epoch boyunca iyileşme yoksa dur
        restore_best_weights=True,  # En iyi ağırlıkları geri yükle
        verbose=1
    )
    
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,              # Öğrenme oranını yarıya indir
        patience=7,              # 7 epoch boyunca iyileşme yoksa
        min_lr=0.00001,
        verbose=1
    )
    
    print(f"\n⏳ Eğitim başlıyor... ({epochs} epoch, batch_size={batch_size})")
    print(f"   📋 Eğitim verisi: {X_train.shape[0]:,} kayıt")
    print(f"   📋 Doğrulama verisi: {X_test.shape[0]:,} kayıt")
    
    start_time = time.time()
    
    # Modeli eğit
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    train_time = time.time() - start_time
    
    # Sonuçları değerlendir
    y_pred_train = model.predict(X_train, verbose=0).flatten()
    y_pred_test = model.predict(X_test, verbose=0).flatten()
    
    # R² skorunu manuel hesapla
    ss_res = np.sum((y_test - y_pred_test) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2_score = 1 - (ss_res / ss_tot)
    
    actual_epochs = len(history.history['loss'])
    
    print(f"\n" + "=" * 50)
    print(f"📊 DERİN ÖĞRENME EĞİTİM SONUÇLARI")
    print(f"=" * 50)
    print(f"   ⏱️ Toplam eğitim süresi: {train_time:.2f} saniye")
    print(f"   📋 Toplam epoch: {actual_epochs} / {epochs}")
    print(f"   📋 Son eğitim kaybı (MSE): {history.history['loss'][-1]:.4f}")
    print(f"   📋 Son doğrulama kaybı (MSE): {history.history['val_loss'][-1]:.4f}")
    print(f"   📋 Son eğitim MAE: {history.history['mae'][-1]:.4f}")
    print(f"   📋 Son doğrulama MAE: {history.history['val_mae'][-1]:.4f}")
    print(f"   📊 Test R² skoru: {r2_score:.4f}")
    
    return {
        'name': 'Deep Learning (Neural Network)',
        'model': model,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'train_time': train_time,
        'history': {
            'loss': [float(x) for x in history.history['loss']],
            'val_loss': [float(x) for x in history.history['val_loss']],
            'mae': [float(x) for x in history.history['mae']],
            'val_mae': [float(x) for x in history.history['val_mae']]
        },
        'actual_epochs': actual_epochs,
        'r2_score': float(r2_score)
    }


def save_deep_learning_model(model, output_dir='data'):
    """
    TensorFlow modelini kaydeder.
    
    İki format:
    1. SavedModel formatı (TensorFlow native)
    2. H5 formatı (daha taşınabilir)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Keras native formatında kaydet (.keras uzantısı TF 2.21+ için zorunlu)
    keras_path = os.path.join(output_dir, 'model_deep_learning.keras')
    model.save(keras_path)
    print(f"   ✅ Keras model kaydedildi: {keras_path}")


if __name__ == '__main__':
    from data_preprocessing import main as preprocess_main
    X_train, X_test, y_train, y_test, scaler, feature_names, stats = preprocess_main()
    result = train_deep_learning_model(X_train, y_train, X_test, y_test)
    save_deep_learning_model(result['model'], output_dir=os.path.join(os.path.dirname(__file__), 'data'))
