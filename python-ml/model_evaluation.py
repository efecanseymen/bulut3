"""
=============================================================================
MODEL DEĞERLENDİRME MODÜLü (Model Evaluation)
=============================================================================
Bu dosya ne yapar?
- Tüm modellerin performansını ölçer ve karşılaştırır
- 3 temel metrik kullanır: MAE, RMSE, R²
- Sonuçları tablo ve grafik olarak sunar
- En iyi modeli belirler

Metrikler ne anlama geliyor?
- MAE (Mean Absolute Error): Ortalama mutlak hata
  → "Tahminlerim gerçek değerden ortalama ne kadar uzak?"
  → Düşük = iyi
  
- RMSE (Root Mean Squared Error): Kök ortalama kare hata
  → MAE gibi ama büyük hatalara daha fazla ceza verir
  → Düşük = iyi
  
- R² (R-Squared): Determinasyon katsayısı
  → "Modelim verinin yüzde kaçını açıklıyor?"
  → 0 = hiç açıklamıyor, 1 = mükemmel açıklıyor
  → Yüksek = iyi (0.80 üzeri genellikle iyi kabul edilir)
=============================================================================
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
import os


def evaluate_model(y_true, y_pred, model_name):
    """
    Tek bir modeli değerlendirir ve metrikleri hesaplar.
    
    Args:
        y_true: Gerçek değerler
        y_pred: Model tahminleri
        model_name: Model adı
    
    Returns:
        dict: Performans metrikleri
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    # Fiyatları gerçek değerlere çevir (100.000$ ile çarp)
    mae_dollars = mae * 100_000
    rmse_dollars = rmse * 100_000
    
    return {
        'model_name': model_name,
        'mae': float(mae),
        'rmse': float(rmse),
        'r2': float(r2),
        'mae_dollars': float(mae_dollars),
        'rmse_dollars': float(rmse_dollars)
    }


def compare_all_models(sklearn_results, dl_result, y_test):
    """
    Tüm modelleri (Scikit-learn + Deep Learning) karşılaştırır.
    
    Bu fonksiyon:
    1. Her model için metrikleri hesaplar
    2. Güzel bir tablo formatında yazdırır
    3. En iyi modeli belirler
    4. Sonuçları JSON olarak kaydeder
    
    Args:
        sklearn_results: Scikit-learn model sonuçları listesi
        dl_result: Deep Learning model sonucu
        y_test: Test seti gerçek değerleri
    
    Returns:
        tuple: (karşılaştırma listesi, en iyi model adı)
    """
    print("\n" + "=" * 70)
    print("📊 TÜM MODELLERİN KARŞILAŞTIRMASI")
    print("=" * 70)
    
    all_results = []
    
    # Scikit-learn modelleri
    for result in sklearn_results:
        metrics = evaluate_model(y_test, result['y_pred_test'], result['name'])
        metrics['train_time'] = result['train_time']
        metrics['cv_mean'] = result.get('cv_mean', None)
        all_results.append(metrics)
    
    # Deep Learning modeli
    if dl_result is not None:
        dl_metrics = evaluate_model(y_test, dl_result['y_pred_test'], dl_result['name'])
        dl_metrics['train_time'] = dl_result['train_time']
        dl_metrics['cv_mean'] = dl_result.get('r2_score', None)
        all_results.append(dl_metrics)
    
    # Tablo başlığı
    print(f"\n{'Model':<30} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'MAE ($)':>12} {'Süre (s)':>10}")
    print("-" * 78)
    
    for r in all_results:
        print(f"{r['model_name']:<30} {r['mae']:>8.4f} {r['rmse']:>8.4f} {r['r2']:>8.4f} ${r['mae_dollars']:>10,.0f} {r['train_time']:>9.2f}s")
    
    # En iyi modeli bul (R² en yüksek)
    best = max(all_results, key=lambda x: x['r2'])
    worst = min(all_results, key=lambda x: x['r2'])
    
    print(f"\n{'=' * 78}")
    print(f"🏆 EN İYİ MODEL: {best['model_name']}")
    print(f"   R² = {best['r2']:.4f} → Verinin %{best['r2']*100:.1f}'ini açıklıyor")
    print(f"   MAE = ${best['mae_dollars']:,.0f} → Tahminler ortalama ${best['mae_dollars']:,.0f} sapıyor")
    print(f"   Eğitim süresi: {best['train_time']:.2f} saniye")
    
    print(f"\n📉 EN KÖTÜ MODEL: {worst['model_name']}")
    print(f"   R² = {worst['r2']:.4f} → Verinin %{worst['r2']*100:.1f}'ini açıklıyor")
    
    # İyileşme oranı
    improvement = ((best['r2'] - worst['r2']) / worst['r2']) * 100
    print(f"\n📈 En iyinin en kötüye göre iyileşmesi: %{improvement:.1f}")
    
    return all_results, best['model_name']


def save_evaluation_results(all_results, best_model_name, output_dir='data'):
    """
    Değerlendirme sonuçlarını JSON dosyasına kaydeder.
    
    Bu veriler:
    - Node.js API tarafından sunulacak
    - PHP admin panelinde gösterilecek
    - Raporlama için kullanılacak
    """
    os.makedirs(output_dir, exist_ok=True)
    
    evaluation = {
        'best_model': best_model_name,
        'models': all_results,
        'evaluation_note': 'R² skoru model kalitesini gösterir. 1.0 = mükemmel, 0.0 = rastgele tahmin'
    }
    
    filepath = os.path.join(output_dir, 'model_evaluation.json')
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(evaluation, f, indent=2, ensure_ascii=False)
    
    print(f"\n   ✅ Değerlendirme sonuçları kaydedildi: {filepath}")
    
    return evaluation


if __name__ == '__main__':
    print("Bu modül doğrudan çalıştırılamaz. main.py üzerinden çalıştırın.")
