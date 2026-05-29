"""
=============================================================================
ANA ÇALIŞTIRMA DOSYASI (Main Pipeline)
=============================================================================
Bu dosya tüm ML pipeline'ını sırasıyla çalıştırır:
1. Veri ön işleme
2. Scikit-learn model eğitimi
3. Deep Learning model eğitimi
4. Model değerlendirme
5. En iyi modeli dışa aktarma
6. Görselleştirmeler oluşturma

Kullanım:
    python main.py
=============================================================================
"""

import os
import sys
import time
import json

# Dosya yollarını ayarla
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
PLOTS_DIR = os.path.join(SCRIPT_DIR, 'plots')

# Kendi modüllerimizi import et
from data_preprocessing import load_data, explore_data, feature_engineering, preprocess_and_split, save_processed_data
from model_training import train_all_models
from deep_learning_model import train_deep_learning_model, save_deep_learning_model
from model_evaluation import compare_all_models, save_evaluation_results
from export_model import export_best_model, verify_exported_model
from visualizations import create_all_visualizations


def main():
    """
    Ana pipeline fonksiyonu.
    Tüm adımları sırasıyla çalıştırır.
    """
    total_start = time.time()
    
    print("\n" + "🏠" * 30)
    print("  AKILLI EV FİYAT TAHMİN SİSTEMİ")
    print("  ML Pipeline Başlatılıyor...")
    print("🏠" * 30 + "\n")
    
    # ========================
    # ADIM 1: VERİ ÖN İŞLEME
    # ========================
    print("\n" + "=" * 70)
    print("📌 ADIM 1/6: VERİ ÖN İŞLEME")
    print("=" * 70)
    
    # Veriyi yükle
    df, feature_names_orig, target_name = load_data()
    
    # Veriyi keşfet
    stats = explore_data(df)
    
    # Özellik mühendisliği
    df_engineered = feature_engineering(df)
    
    # Ön işle ve böl
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_and_split(df_engineered)
    
    # Kaydet
    save_processed_data(df_engineered, X_train, X_test, y_train, y_test, feature_names, DATA_DIR)
    
    # ================================
    # ADIM 2: SCIKIT-LEARN MODELLERİ
    # ================================
    print("\n" + "=" * 70)
    print("📌 ADIM 2/6: SCIKIT-LEARN MODEL EĞİTİMİ")
    print("=" * 70)
    
    sklearn_results = train_all_models(X_train, y_train, X_test, y_test)
    
    # ================================
    # ADIM 3: DERİN ÖĞRENME MODELİ
    # ================================
    print("\n" + "=" * 70)
    print("📌 ADIM 3/6: DERİN ÖĞRENME MODEL EĞİTİMİ")
    print("=" * 70)
    
    try:
        dl_result = train_deep_learning_model(X_train, y_train, X_test, y_test, epochs=100, batch_size=32)
        save_deep_learning_model(dl_result['model'], DATA_DIR)
    except Exception as e:
        print(f"\n   ⚠️ Deep Learning eğitimi başarısız oldu: {e}")
        print(f"   📋 Scikit-learn modelleriyle devam ediliyor...")
        dl_result = None
    
    # ========================
    # ADIM 4: DEĞERLENDİRME
    # ========================
    print("\n" + "=" * 70)
    print("📌 ADIM 4/6: MODEL DEĞERLENDİRME")
    print("=" * 70)
    
    evaluation_results, best_model_name = compare_all_models(sklearn_results, dl_result, y_test)
    save_evaluation_results(evaluation_results, best_model_name, DATA_DIR)
    
    # ========================
    # ADIM 5: MODEL AKTARMA
    # ========================
    print("\n" + "=" * 70)
    print("📌 ADIM 5/6: EN İYİ MODELİ DIŞA AKTARMA")
    print("=" * 70)
    
    # En iyi Scikit-learn modelini bul
    best_sklearn = max(sklearn_results, key=lambda x: x['cv_mean'])
    
    # Eğer DL daha iyiyse onu kullan, değilse sklearn modelini
    if dl_result and dl_result.get('r2_score', 0) > best_sklearn['cv_mean']:
        print(f"   📋 Deep Learning modeli daha iyi, ancak sklearn modeli dışa aktarılıyor")
        print(f"      (joblib ile daha kolay yüklenir)")
    
    export_best_model(
        best_sklearn['model'], 
        scaler, 
        feature_names, 
        best_sklearn['name'],
        DATA_DIR
    )
    verify_exported_model(DATA_DIR)
    
    # ========================
    # ADIM 6: GÖRSELLEŞTİRME
    # ========================
    print("\n" + "=" * 70)
    print("📌 ADIM 6/6: GÖRSELLEŞTİRMELER")
    print("=" * 70)
    
    create_all_visualizations(
        df_engineered, sklearn_results, dl_result,
        evaluation_results, feature_names, y_test, PLOTS_DIR
    )
    
    # ========================
    # ÖZET
    # ========================
    total_time = time.time() - total_start
    
    print("\n" + "🎉" * 30)
    print("  ML PIPELINE TAMAMLANDI!")
    print("🎉" * 30)
    
    print(f"\n📊 Toplam süre: {total_time:.2f} saniye ({total_time/60:.1f} dakika)")
    print(f"🏆 En iyi model: {best_model_name}")
    print(f"📁 Veriler: {DATA_DIR}/")
    print(f"📊 Grafikler: {PLOTS_DIR}/")
    
    print(f"\n📋 Oluşturulan dosyalar:")
    for root, dirs, files in os.walk(DATA_DIR):
        for f in files:
            filepath = os.path.join(root, f)
            size = os.path.getsize(filepath) / 1024
            print(f"   📄 {os.path.relpath(filepath, SCRIPT_DIR)} ({size:.1f} KB)")
    
    for root, dirs, files in os.walk(PLOTS_DIR):
        for f in files:
            filepath = os.path.join(root, f)
            size = os.path.getsize(filepath) / 1024
            print(f"   📊 {os.path.relpath(filepath, SCRIPT_DIR)} ({size:.1f} KB)")
    
    return {
        'best_model': best_model_name,
        'total_time': total_time,
        'sklearn_results': sklearn_results,
        'dl_result': dl_result,
        'evaluation_results': evaluation_results
    }


if __name__ == '__main__':
    main()
