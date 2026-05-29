"""
=============================================================================
GÖRSELLEŞTİRME MODÜLü (Visualizations)
=============================================================================
Bu dosya ne yapar?
- Veri ve model sonuçlarını grafiklere dönüştürür
- 6 farklı grafik üretir:
  1. Özellik korelasyon ısı haritası (Heatmap)
  2. Ev fiyatı dağılımı (Histogram)
  3. Gerçek vs Tahmin karşılaştırması (Scatter plot)
  4. Model performans karşılaştırma çubuk grafiği
  5. Özellik önem sıralaması (Feature Importance)
  6. Deep Learning eğitim süreci (Loss curves)
- Grafikleri PNG olarak kaydeder

Neden görselleştirme önemli?
- Veriyi anlamak için görseller rakamlardan daha etkili
- Modelin nerede iyi/kötü çalıştığını gösterir
- Rapor ve sunumlar için gerekli
=============================================================================
"""

import matplotlib
matplotlib.use('Agg')  # GUI olmadan grafik oluştur (sunucu ortamı için)

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os


# Grafik stilini ayarla
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['figure.dpi'] = 150


def plot_correlation_heatmap(df, output_dir='plots'):
    """
    Özellikler arası korelasyon ısı haritası.
    
    Korelasyon ne demek?
    - İki değişken arasındaki ilişkinin gücü ve yönü
    - +1: Mükemmel pozitif ilişki (biri artarsa diğeri de artar)
    - -1: Mükemmel negatif ilişki (biri artarsa diğeri azalır)
    - 0: İlişki yok
    
    Bu grafik bize ne söyler?
    - Hangi özellikler ev fiyatıyla en çok ilişkili
    - Hangi özellikler birbirleriyle ilişkili (multicollinearity)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    corr_matrix = df.corr()
    
    sns.heatmap(
        corr_matrix, 
        annot=True,           # Sayıları göster
        fmt='.2f',            # 2 ondalık basamak
        cmap='RdYlBu_r',     # Renk paleti (kırmızı-sarı-mavi)
        center=0,             # 0'ı merkeze al
        square=True,
        linewidths=0.5,
        ax=ax
    )
    
    ax.set_title('Ozellik Korelasyon Isi Haritasi', fontsize=16, fontweight='bold', pad=20)
    
    filepath = os.path.join(output_dir, 'correlation_heatmap.png')
    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Korelasyon ısı haritası kaydedildi: {filepath}")
    return filepath


def plot_price_distribution(df, output_dir='plots'):
    """
    Ev fiyatı dağılımı histogramı.
    
    Bu grafik bize ne söyler?
    - Fiyatların genel dağılımı (normal mi, çarpık mı?)
    - En yaygın fiyat aralığı
    - Aykırı değerler (çok pahalı/ucuz evler)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Histogram
    axes[0].hist(df['MedHouseVal'] * 100_000, bins=50, color='#3498db', edgecolor='white', alpha=0.8)
    axes[0].set_title('Ev Fiyati Dagilimi', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Medyan Ev Fiyati ($)', fontsize=12)
    axes[0].set_ylabel('Frekans', fontsize=12)
    axes[0].axvline(df['MedHouseVal'].mean() * 100_000, color='red', linestyle='--', label=f'Ortalama: ${df["MedHouseVal"].mean()*100_000:,.0f}')
    axes[0].legend(fontsize=10)
    
    # Box plot
    box_data = df['MedHouseVal'] * 100_000
    bp = axes[1].boxplot(box_data, vert=True, patch_artist=True)
    bp['boxes'][0].set_facecolor('#2ecc71')
    bp['boxes'][0].set_alpha(0.7)
    axes[1].set_title('Ev Fiyati Box Plot', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Medyan Ev Fiyati ($)', fontsize=12)
    
    filepath = os.path.join(output_dir, 'price_distribution.png')
    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Fiyat dağılımı grafiği kaydedildi: {filepath}")
    return filepath


def plot_actual_vs_predicted(y_test, predictions_dict, output_dir='plots'):
    """
    Gerçek vs Tahmin scatter plot.
    
    Bu grafik bize ne söyler?
    - Noktalar köşegen çizgiye ne kadar yakınsa model o kadar iyi
    - Köşegenden uzak noktalar = model orada yanılıyor
    - Her model için ayrı grafik
    
    Args:
        y_test: Gerçek ev fiyatları
        predictions_dict: {model_adı: tahminler} sözlüğü
    """
    os.makedirs(output_dir, exist_ok=True)
    
    n_models = len(predictions_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 6))
    
    if n_models == 1:
        axes = [axes]
    
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#9b59b6']
    
    for idx, (model_name, y_pred) in enumerate(predictions_dict.items()):
        ax = axes[idx]
        
        # Scatter plot
        ax.scatter(y_test, y_pred, alpha=0.3, s=10, color=colors[idx % len(colors)])
        
        # Mükemmel tahmin çizgisi (köşegen)
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Mukemmel Tahmin')
        
        # R² skoru hesapla
        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        ax.set_title(f'{model_name}\nR² = {r2:.4f}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Gercek Fiyat', fontsize=10)
        ax.set_ylabel('Tahmin Edilen Fiyat', fontsize=10)
        ax.legend(fontsize=9)
    
    fig.suptitle('Gercek vs Tahmin Edilen Ev Fiyatlari', fontsize=16, fontweight='bold', y=1.02)
    
    filepath = os.path.join(output_dir, 'actual_vs_predicted.png')
    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Gerçek vs Tahmin grafiği kaydedildi: {filepath}")
    return filepath


def plot_model_comparison(evaluation_results, output_dir='plots'):
    """
    Model performans karşılaştırma çubuk grafiği.
    
    3 metrik yan yana gösterilir: MAE, RMSE, R²
    En iyi model yeşil ile vurgulanır.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    model_names = [r['model_name'] for r in evaluation_results]
    short_names = [name.replace('(', '\n(') for name in model_names]
    
    # En iyi model indeksini bul (R² en yüksek)
    best_idx = max(range(len(evaluation_results)), key=lambda i: evaluation_results[i]['r2'])
    
    # Renk listesi (en iyi model yeşil)
    colors = ['#3498db'] * len(model_names)
    colors[best_idx] = '#2ecc71'
    
    # MAE grafiği
    mae_values = [r['mae'] for r in evaluation_results]
    bars1 = axes[0].bar(short_names, mae_values, color=colors, edgecolor='white', linewidth=1.5)
    axes[0].set_title('MAE (Ortalama Mutlak Hata)\nDusuk = Iyi', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('MAE', fontsize=11)
    for bar, val in zip(bars1, mae_values):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # RMSE grafiği
    rmse_values = [r['rmse'] for r in evaluation_results]
    bars2 = axes[1].bar(short_names, rmse_values, color=colors, edgecolor='white', linewidth=1.5)
    axes[1].set_title('RMSE (Kok Ortalama Kare Hata)\nDusuk = Iyi', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('RMSE', fontsize=11)
    for bar, val in zip(bars2, rmse_values):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # R² grafiği
    r2_values = [r['r2'] for r in evaluation_results]
    bars3 = axes[2].bar(short_names, r2_values, color=colors, edgecolor='white', linewidth=1.5)
    axes[2].set_title('R² (Determinasyon Katsayisi)\nYuksek = Iyi', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('R²', fontsize=11)
    axes[2].set_ylim(0, 1.1)
    for bar, val in zip(bars3, r2_values):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    fig.suptitle('Model Performans Karsilastirmasi', fontsize=16, fontweight='bold', y=1.02)
    
    filepath = os.path.join(output_dir, 'model_comparison.png')
    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Model karşılaştırma grafiği kaydedildi: {filepath}")
    return filepath


def plot_feature_importance(feature_names, importances, model_name, output_dir='plots'):
    """
    Özellik önem sıralaması grafiği.
    
    Bu grafik bize ne söyler?
    - Hangi özellikler ev fiyatını en çok etkiliyor?
    - En üstteki özellik = en önemli
    - Model buna göre karar veriyor
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Önem sırasına göre sırala
    sorted_idx = np.argsort(importances)
    sorted_features = [feature_names[i] for i in sorted_idx]
    sorted_importances = importances[sorted_idx]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Yatay çubuk grafiği
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_features)))
    bars = ax.barh(sorted_features, sorted_importances, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_title(f'Ozellik Onem Siralamasi\n({model_name})', fontsize=14, fontweight='bold')
    ax.set_xlabel('Onem Skoru', fontsize=12)
    
    # Değerleri çubukların yanına yaz
    for bar, val in zip(bars, sorted_importances):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2.,
                f'{val:.4f}', ha='left', va='center', fontsize=9)
    
    filepath = os.path.join(output_dir, 'feature_importance.png')
    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Özellik önem grafiği kaydedildi: {filepath}")
    return filepath


def plot_training_history(history, output_dir='plots'):
    """
    Deep Learning eğitim süreci grafikleri.
    
    Bu grafikler ne gösterir?
    - Loss (kayıp) epoch'lar boyunca nasıl azalıyor
    - Eğitim ve doğrulama kaybı arasındaki fark
    - Eğer doğrulama kaybı artmaya başlarsa = overfitting
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    epochs = range(1, len(history['loss']) + 1)
    
    # Loss grafiği
    axes[0].plot(epochs, history['loss'], 'b-', linewidth=2, label='Egitim Loss', alpha=0.8)
    axes[0].plot(epochs, history['val_loss'], 'r-', linewidth=2, label='Dogrulama Loss', alpha=0.8)
    axes[0].set_title('Model Kaybi (Loss) - MSE', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # MAE grafiği
    axes[1].plot(epochs, history['mae'], 'b-', linewidth=2, label='Egitim MAE', alpha=0.8)
    axes[1].plot(epochs, history['val_mae'], 'r-', linewidth=2, label='Dogrulama MAE', alpha=0.8)
    axes[1].set_title('Ortalama Mutlak Hata (MAE)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    fig.suptitle('Derin Ogrenme Egitim Sureci', fontsize=16, fontweight='bold', y=1.02)
    
    filepath = os.path.join(output_dir, 'training_history.png')
    plt.tight_layout()
    plt.savefig(filepath, bbox_inches='tight')
    plt.close()
    
    print(f"   ✅ Eğitim süreci grafiği kaydedildi: {filepath}")
    return filepath


def create_all_visualizations(df, sklearn_results, dl_result, evaluation_results, 
                               feature_names, y_test, output_dir='plots'):
    """
    Tüm grafikleri oluşturur.
    """
    print("\n" + "=" * 60)
    print("📊 GÖRSELLEŞTİRMELER OLUŞTURULUYOR")
    print("=" * 60)
    
    plots = []
    
    # 1. Korelasyon ısı haritası
    plots.append(plot_correlation_heatmap(df, output_dir))
    
    # 2. Fiyat dağılımı
    plots.append(plot_price_distribution(df, output_dir))
    
    # 3. Gerçek vs Tahmin
    predictions = {}
    for r in sklearn_results:
        predictions[r['name']] = r['y_pred_test']
    if dl_result:
        predictions[dl_result['name']] = dl_result['y_pred_test']
    plots.append(plot_actual_vs_predicted(y_test, predictions, output_dir))
    
    # 4. Model karşılaştırma
    plots.append(plot_model_comparison(evaluation_results, output_dir))
    
    # 5. Feature importance (Random Forest veya Gradient Boosting'den)
    for r in sklearn_results:
        if 'feature_importances' in r:
            plots.append(plot_feature_importance(
                feature_names, np.array(r['feature_importances']), r['name'], output_dir
            ))
            break  # İlk bulunanı kullan
    
    # 6. Deep Learning eğitim süreci
    if dl_result and 'history' in dl_result:
        plots.append(plot_training_history(dl_result['history'], output_dir))
    
    print(f"\n   📊 Toplam {len(plots)} grafik oluşturuldu!")
    return plots


if __name__ == '__main__':
    print("Bu modül doğrudan çalıştırılamaz. main.py üzerinden çalıştırın.")
