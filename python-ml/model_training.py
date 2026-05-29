"""
=============================================================================
MODEL EĞİTİMİ MODÜLü (Model Training) - Scikit-learn
=============================================================================
Bu dosya ne yapar?
- 3 farklı Scikit-learn modeli eğitir:
  1. Linear Regression (Doğrusal Regresyon)
  2. Random Forest Regressor (Rastgele Orman)
  3. Gradient Boosting Regressor (Gradyan Artırma)
- Her modeli eğitim verisiyle eğitir
- Test verisi üzerinde tahmin yapar
- Sonuçları döndürür

Neden 3 farklı model?
- Her modelin güçlü/zayıf yönleri var
- Linear Regression: Basit, hızlı, yorumlanabilir ama karmaşık ilişkileri yakalayamaz
- Random Forest: Karmaşık ilişkileri yakalar, overfitting'e dayanıklı
- Gradient Boosting: En yüksek doğruluk, ama daha yavaş
- Karşılaştırarak en iyisini seçeriz
=============================================================================
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
import time
import json
import os


def train_linear_regression(X_train, y_train, X_test, y_test):
    """
    Doğrusal Regresyon (Linear Regression) modeli eğitir.
    
    Nasıl çalışır?
    - En basit ML modeli
    - y = w1*x1 + w2*x2 + ... + wn*xn + b formülü
    - Her özellik için bir ağırlık (weight) öğrenir
    - Örn: Gelir arttıkça ev fiyatı artar → gelir'in ağırlığı pozitif olur
    
    Avantajları:
    - Çok hızlı eğitilir
    - Kolay yorumlanır (hangi özellik ne kadar etkili)
    
    Dezavantajları:
    - Sadece doğrusal ilişkileri yakalar
    - Karmaşık veri kalıplarını kaçırır
    """
    print("\n" + "-" * 50)
    print("📈 Model 1: Linear Regression (Doğrusal Regresyon)")
    print("-" * 50)
    
    start_time = time.time()
    
    # Modeli oluştur ve eğit
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    
    # Tahminler
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Cross-validation (5-fold)
    # Veriyi 5 parçaya böl, her seferinde 1 parçayı test olarak kullan
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    print(f"   ⏱️ Eğitim süresi: {train_time:.4f} saniye")
    print(f"   📊 Cross-validation R² ortalaması: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    # Katsayıları göster (hangi özellik ne kadar etkili)
    print(f"   📋 Model katsayı sayısı: {len(model.coef_)}")
    
    return {
        'name': 'Linear Regression',
        'model': model,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'train_time': train_time,
        'cv_scores': cv_scores.tolist(),
        'cv_mean': float(cv_scores.mean()),
        'cv_std': float(cv_scores.std())
    }


def train_random_forest(X_train, y_train, X_test, y_test):
    """
    Rastgele Orman (Random Forest) modeli eğitir.
    
    Nasıl çalışır?
    - Birden fazla karar ağacı (decision tree) oluşturur (varsayılan: 100 ağaç)
    - Her ağaç verinin rastgele bir alt kümesinden öğrenir
    - Tüm ağaçların tahminlerinin ortalamasını alır
    - "Wisdom of crowds" (kalabalığın bilgeliği) prensibi
    
    Avantajları:
    - Karmaşık, doğrusal olmayan ilişkileri yakalar
    - Overfitting'e (ezber yapma) dayanıklı
    - Feature importance (özellik önem sırası) verir
    
    Dezavantajları:
    - Linear Regression'dan daha yavaş
    - Daha fazla bellek kullanır
    
    Hiperparametreler:
    - n_estimators=200: 200 ağaç kullan
    - max_depth=15: Her ağaç en fazla 15 seviye derin olsun (overfitting önleme)
    - min_samples_split=5: Bir düğümü bölmek için en az 5 örnek olmalı
    - random_state=42: Sonuçların tekrarlanabilir olması için
    """
    print("\n" + "-" * 50)
    print("🌲 Model 2: Random Forest (Rastgele Orman)")
    print("-" * 50)
    
    start_time = time.time()
    
    model = RandomForestRegressor(
        n_estimators=200,      # 200 karar ağacı
        max_depth=15,          # Maksimum derinlik
        min_samples_split=5,   # Minimum bölme örneği
        min_samples_leaf=2,    # Yaprakta minimum örnek
        random_state=42,
        n_jobs=-1              # Tüm CPU çekirdeklerini kullan
    )
    model.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    print(f"   ⏱️ Eğitim süresi: {train_time:.4f} saniye")
    print(f"   📊 Cross-validation R² ortalaması: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    # Feature importance (hangi özellikler en önemli?)
    importances = model.feature_importances_
    print(f"   📋 En önemli özellik indeksi: {np.argmax(importances)} (önem: {importances.max():.4f})")
    
    return {
        'name': 'Random Forest',
        'model': model,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'train_time': train_time,
        'cv_scores': cv_scores.tolist(),
        'cv_mean': float(cv_scores.mean()),
        'cv_std': float(cv_scores.std()),
        'feature_importances': importances.tolist()
    }


def train_gradient_boosting(X_train, y_train, X_test, y_test):
    """
    Gradyan Artırma (Gradient Boosting) modeli eğitir.
    
    Nasıl çalışır?
    - Sırayla küçük karar ağaçları oluşturur
    - Her yeni ağaç, önceki ağaçların hatalarını düzeltmeye çalışır
    - Adım adım "boosting" yaparak modeli güçlendirir
    - Hatalar azaldıkça model daha iyi tahmin yapar
    
    Random Forest vs Gradient Boosting:
    - RF: Ağaçlar paralel, bağımsız → daha hızlı
    - GB: Ağaçlar sıralı, birbirine bağımlı → daha doğru ama yavaş
    
    Hiperparametreler:
    - n_estimators=300: 300 ağaç sırayla oluştur
    - learning_rate=0.1: Her adımda ne kadar öğrenilecek (küçük = yavaş ama stabil)
    - max_depth=5: Her ağaç sığ olsun (boosting'de sığ ağaçlar daha iyi çalışır)
    - subsample=0.8: Her ağaç verinin %80'ini görsün (overfitting önleme)
    """
    print("\n" + "-" * 50)
    print("🚀 Model 3: Gradient Boosting (Gradyan Artırma)")
    print("-" * 50)
    
    start_time = time.time()
    
    model = GradientBoostingRegressor(
        n_estimators=300,       # 300 boosting adımı
        learning_rate=0.1,      # Öğrenme oranı
        max_depth=5,            # Sığ ağaçlar
        subsample=0.8,          # Veri alt örneklemesi
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    train_time = time.time() - start_time
    
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
    
    print(f"   ⏱️ Eğitim süresi: {train_time:.4f} saniye")
    print(f"   📊 Cross-validation R² ortalaması: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    return {
        'name': 'Gradient Boosting',
        'model': model,
        'y_pred_train': y_pred_train,
        'y_pred_test': y_pred_test,
        'train_time': train_time,
        'cv_scores': cv_scores.tolist(),
        'cv_mean': float(cv_scores.mean()),
        'cv_std': float(cv_scores.std()),
        'feature_importances': model.feature_importances_.tolist()
    }


def train_all_models(X_train, y_train, X_test, y_test):
    """
    Tüm modelleri sırasıyla eğitir ve sonuçları toplar.
    
    Returns:
        list: Her model için sonuç dict'leri listesi
    """
    print("\n" + "🧠" * 30)
    print("  SCIKIT-LEARN MODEL EĞİTİMİ BAŞLATILIYOR")
    print("🧠" * 30)
    
    results = []
    
    # Model 1: Linear Regression
    lr_result = train_linear_regression(X_train, y_train, X_test, y_test)
    results.append(lr_result)
    
    # Model 2: Random Forest
    rf_result = train_random_forest(X_train, y_train, X_test, y_test)
    results.append(rf_result)
    
    # Model 3: Gradient Boosting
    gb_result = train_gradient_boosting(X_train, y_train, X_test, y_test)
    results.append(gb_result)
    
    print("\n" + "=" * 50)
    print("📊 MODEL EĞİTİM ÖZETİ")
    print("=" * 50)
    print(f"\n   {'Model':<25} {'CV R²':>10} {'Eğitim Süresi':>15}")
    print(f"   {'-'*50}")
    for r in results:
        print(f"   {r['name']:<25} {r['cv_mean']:>10.4f} {r['train_time']:>12.4f}s")
    
    best = max(results, key=lambda x: x['cv_mean'])
    print(f"\n   🏆 En iyi model: {best['name']} (R² = {best['cv_mean']:.4f})")
    
    return results


if __name__ == '__main__':
    # Bağımsız çalıştırma için
    from data_preprocessing import main as preprocess_main
    X_train, X_test, y_train, y_test, scaler, feature_names, stats = preprocess_main()
    results = train_all_models(X_train, y_train, X_test, y_test)
