"""
=============================================================================
VERİ ÖN İŞLEME MODÜLü (Data Preprocessing)
=============================================================================
Bu dosya ne yapar?
- California Housing veri setini Scikit-learn'den yükler
- Veriyi inceler (boyut, istatistik, eksik veri kontrolü)
- Özellik mühendisliği yapar (yeni feature'lar türetir)
- Veriyi normalize eder (StandardScaler ile)
- Train/test olarak böler (%80 eğitim, %20 test)
- İşlenmiş veriyi CSV olarak kaydeder
- MongoDB'ye veri yükler (opsiyonel)

Neden bu adım önemli?
- ML modellerinin iyi performans göstermesi için veri temiz ve düzenli olmalı
- Normalizasyon, farklı ölçeklerdeki özellikleri aynı seviyeye getirir
- Feature engineering, modelin daha iyi öğrenmesini sağlar
=============================================================================
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os
import json


def load_data():
    """
    California Housing veri setini yükler.
    
    Bu veri seti 1990 Kaliforniya nüfus sayımından geliyor.
    Her satır bir "block group" (mahalle) temsil ediyor.
    
    Özellikler (Features):
    - MedInc: Medyan gelir (10.000$ cinsinden)
    - HouseAge: Medyan ev yaşı
    - AveRooms: Ortalama oda sayısı
    - AveBedrms: Ortalama yatak odası sayısı
    - Population: Nüfus
    - AveOccup: Ortalama hane büyüklüğü
    - Latitude: Enlem
    - Longitude: Boylam
    
    Hedef (Target):
    - MedHouseVal: Medyan ev fiyatı (100.000$ cinsinden)
    
    Returns:
        tuple: (DataFrame, feature_names, target_name)
    """
    print("=" * 60)
    print("📊 California Housing Veri Seti Yükleniyor...")
    print("=" * 60)
    
    # Scikit-learn'den veri setini yükle
    housing = fetch_california_housing()
    
    # DataFrame'e dönüştür (tablo formatı)
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['MedHouseVal'] = housing.target  # Hedef değişkeni ekle
    
    print(f"\n✅ Veri seti başarıyla yüklendi!")
    print(f"   📋 Toplam kayıt sayısı: {len(df):,}")
    print(f"   📋 Özellik sayısı: {len(housing.feature_names)}")
    print(f"   📋 Hedef değişken: MedHouseVal (Medyan Ev Fiyatı)")
    
    return df, housing.feature_names, 'MedHouseVal'


def explore_data(df):
    """
    Veri setini keşfeder ve temel istatistikleri yazdırır.
    
    Bu adım neden önemli?
    - Verinin genel yapısını anlamak
    - Eksik veri var mı kontrol etmek
    - Aykırı değerleri (outlier) tespit etmek
    - Özelliklerin dağılımını görmek
    
    Args:
        df: Veri seti DataFrame'i
    
    Returns:
        dict: Veri seti istatistikleri
    """
    print("\n" + "=" * 60)
    print("🔍 VERİ KEŞFİ (Exploratory Data Analysis)")
    print("=" * 60)
    
    # 1. Temel bilgiler
    print("\n📌 Veri Seti Şekli:", df.shape)
    print(f"   → {df.shape[0]} satır (kayıt), {df.shape[1]} sütun (özellik)")
    
    # 2. Veri tipleri
    print("\n📌 Veri Tipleri:")
    for col in df.columns:
        print(f"   {col}: {df[col].dtype}")
    
    # 3. Eksik veri kontrolü
    missing = df.isnull().sum()
    print("\n📌 Eksik Veri Kontrolü:")
    if missing.sum() == 0:
        print("   ✅ Hiç eksik veri yok! (Bu veri seti temiz geliyor)")
    else:
        print(missing[missing > 0])
    
    # 4. Temel istatistikler
    print("\n📌 Temel İstatistikler:")
    stats = df.describe()
    print(stats.to_string())
    
    # 5. Hedef değişken analizi
    print("\n📌 Hedef Değişken (Ev Fiyatı) Analizi:")
    target = df['MedHouseVal']
    print(f"   Minimum fiyat: ${target.min() * 100_000:,.0f}")
    print(f"   Maksimum fiyat: ${target.max() * 100_000:,.0f}")
    print(f"   Ortalama fiyat: ${target.mean() * 100_000:,.0f}")
    print(f"   Medyan fiyat:   ${target.median() * 100_000:,.0f}")
    
    # 6. Korelasyon analizi (hangi özellikler fiyatla en çok ilişkili?)
    print("\n📌 Ev Fiyatı ile Korelasyon (en ilişkili özellikler):")
    correlations = df.corr()['MedHouseVal'].drop('MedHouseVal').sort_values(ascending=False)
    for feature, corr in correlations.items():
        bar = "█" * int(abs(corr) * 20)
        direction = "↑" if corr > 0 else "↓"
        print(f"   {feature:12s}: {corr:+.3f} {direction} {bar}")
    
    # İstatistikleri dict olarak döndür (MongoDB'ye kaydetmek için)
    stats_dict = {
        'total_records': int(len(df)),
        'features': list(df.columns),
        'missing_values': int(missing.sum()),
        'target_stats': {
            'min': float(target.min()),
            'max': float(target.max()),
            'mean': float(target.mean()),
            'median': float(target.median()),
            'std': float(target.std())
        },
        'correlations': {k: float(v) for k, v in correlations.items()}
    }
    
    return stats_dict


def feature_engineering(df):
    """
    Özellik Mühendisliği - Mevcut özelliklerden yeni anlamlı özellikler türetir.
    
    Neden Feature Engineering?
    - Ham veriden daha anlamlı bilgiler çıkarır
    - Modelin öğrenmesini kolaylaştırır
    - Örn: "oda sayısı" ve "yatak odası" yerine "yatak odası oranı" 
      daha bilgilendirici olabilir
    
    Args:
        df: Orijinal DataFrame
    
    Returns:
        DataFrame: Yeni özellikler eklenmiş DataFrame
    """
    print("\n" + "=" * 60)
    print("⚙️ ÖZELLİK MÜHENDİSLİĞİ (Feature Engineering)")
    print("=" * 60)
    
    df_new = df.copy()
    
    # 1. Yatak odası oranı = Yatak odası / Toplam oda
    # Bu oran evin yapısı hakkında bilgi verir
    df_new['BedroomRatio'] = df_new['AveBedrms'] / df_new['AveRooms']
    print("   ✅ BedroomRatio oluşturuldu (Yatak Odası / Toplam Oda)")
    
    # 2. Kişi başına oda = Toplam oda / Nüfus
    # Kalabalık mı değil mi gösterir
    df_new['RoomsPerPerson'] = df_new['AveRooms'] / df_new['AveOccup']
    print("   ✅ RoomsPerPerson oluşturuldu (Oda / Kişi)")
    
    # 3. Nüfus yoğunluğu log'u (çok büyük değerleri normalize etmek için)
    df_new['PopulationLog'] = np.log1p(df_new['Population'])
    print("   ✅ PopulationLog oluşturuldu (Log nüfus)")
    
    # 4. Konum bazlı özellik: Merkeze uzaklık
    # San Francisco merkezine yaklaşık uzaklık (Öklidyen)
    sf_lat, sf_lon = 37.7749, -122.4194
    df_new['DistToSF'] = np.sqrt(
        (df_new['Latitude'] - sf_lat) ** 2 + 
        (df_new['Longitude'] - sf_lon) ** 2
    )
    print("   ✅ DistToSF oluşturuldu (San Francisco'ya uzaklık)")
    
    # Sonsuz ve NaN değerleri temizle
    df_new.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_new.fillna(df_new.median(), inplace=True)
    
    print(f"\n   📋 Orijinal özellik sayısı: {df.shape[1] - 1}")
    print(f"   📋 Yeni özellik sayısı: {df_new.shape[1] - 1}")
    print(f"   📋 Eklenen özellikler: 4 adet")
    
    return df_new


def preprocess_and_split(df, target_column='MedHouseVal', test_size=0.2, random_state=42):
    """
    Veriyi ön işler ve eğitim/test olarak böler.
    
    Adımlar:
    1. Özellikler (X) ve hedef (y) ayırma
    2. StandardScaler ile normalizasyon
       - Her özelliği ortalaması=0, standart sapması=1 olacak şekilde dönüştürür
       - Bu, farklı ölçeklerdeki özelliklerin modeli yanıltmasını önler
       - Örn: Gelir 1-15 arası, Nüfus 1-35000 arası → ikisi de aynı ölçeğe gelir
    3. %80 eğitim, %20 test olarak bölme
       - Eğitim seti: Model bundan öğrenir
       - Test seti: Modelin hiç görmediği veri, performansı ölçmek için
    
    Args:
        df: İşlenmiş DataFrame
        target_column: Hedef değişken adı
        test_size: Test seti oranı (varsayılan %20)
        random_state: Rastgelelik tohumu (tekrarlanabilirlik için)
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler, feature_names)
    """
    print("\n" + "=" * 60)
    print("✂️ VERİ BÖLME & NORMALİZASYON")
    print("=" * 60)
    
    # Özellikler ve hedef ayırma
    feature_names = [col for col in df.columns if col != target_column]
    X = df[feature_names].values
    y = df[target_column].values
    
    # Train/Test bölme
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"   📋 Eğitim seti: {X_train.shape[0]:,} kayıt ({(1-test_size)*100:.0f}%)")
    print(f"   📋 Test seti:   {X_test.shape[0]:,} kayıt ({test_size*100:.0f}%)")
    
    # StandardScaler ile normalizasyon
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # Eğitim verisinden öğren ve dönüştür
    X_test_scaled = scaler.transform(X_test)          # Test verisini aynı ölçekle dönüştür
    
    print(f"\n   ✅ StandardScaler uygulandı")
    print(f"   📋 Normalizasyon öncesi (ilk özellik) - Ort: {X_train[:, 0].mean():.2f}, Std: {X_train[:, 0].std():.2f}")
    print(f"   📋 Normalizasyon sonrası (ilk özellik) - Ort: {X_train_scaled[:, 0].mean():.2f}, Std: {X_train_scaled[:, 0].std():.2f}")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


def save_processed_data(df, X_train, X_test, y_train, y_test, feature_names, output_dir='data'):
    """
    İşlenmiş veriyi CSV dosyalarına kaydeder.
    
    Neden kaydediyoruz?
    - Java Weka servisi de aynı veriyi kullanacak (ARFF formatına dönüştürmek için)
    - Node.js API'si veri istatistiklerini sunacak
    - AWS S3'e yüklemek için
    - Tekrar çalıştırmak gerektiğinde hızlıca yüklemek için
    
    Args:
        df: Tam DataFrame
        X_train, X_test, y_train, y_test: Bölünmüş veri
        feature_names: Özellik isimleri
        output_dir: Çıktı klasörü
    """
    print("\n" + "=" * 60)
    print("💾 VERİ KAYDETME")
    print("=" * 60)
    
    # Çıktı klasörünü oluştur
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Tam veri seti
    df.to_csv(os.path.join(output_dir, 'housing_full.csv'), index=False)
    print(f"   ✅ housing_full.csv kaydedildi ({len(df):,} kayıt)")
    
    # 2. Eğitim seti
    train_df = pd.DataFrame(X_train, columns=feature_names)
    train_df['MedHouseVal'] = y_train
    train_df.to_csv(os.path.join(output_dir, 'housing_train.csv'), index=False)
    print(f"   ✅ housing_train.csv kaydedildi ({len(train_df):,} kayıt)")
    
    # 3. Test seti
    test_df = pd.DataFrame(X_test, columns=feature_names)
    test_df['MedHouseVal'] = y_test
    test_df.to_csv(os.path.join(output_dir, 'housing_test.csv'), index=False)
    print(f"   ✅ housing_test.csv kaydedildi ({len(test_df):,} kayıt)")
    
    # 4. Özellik isimleri ve istatistikler (JSON)
    metadata = {
        'feature_names': feature_names,
        'total_records': len(df),
        'train_records': len(train_df),
        'test_records': len(test_df),
        'target_column': 'MedHouseVal'
    }
    with open(os.path.join(output_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"   ✅ metadata.json kaydedildi")
    
    print(f"\n   📁 Tüm dosyalar '{output_dir}/' klasörüne kaydedildi")


def main():
    """
    Ana fonksiyon - Tüm veri ön işleme adımlarını sırasıyla çalıştırır.
    """
    print("\n" + "🔄" * 30)
    print("  VERİ ÖN İŞLEME PIPELINE'I BAŞLATILIYOR")
    print("🔄" * 30 + "\n")
    
    # Adım 1: Veriyi yükle
    df, feature_names, target_name = load_data()
    
    # Adım 2: Veriyi keşfet
    stats = explore_data(df)
    
    # Adım 3: Özellik mühendisliği
    df_engineered = feature_engineering(df)
    
    # Adım 4: Ön işle ve böl
    X_train, X_test, y_train, y_test, scaler, new_feature_names = preprocess_and_split(df_engineered)
    
    # Adım 5: Kaydet
    output_dir = os.path.join(os.path.dirname(__file__), 'data')
    save_processed_data(df_engineered, X_train, X_test, y_train, y_test, new_feature_names, output_dir)
    
    # Scaler'ı da kaydet (tahmin yaparken lazım olacak)
    import joblib
    scaler_path = os.path.join(output_dir, 'scaler.joblib')
    joblib.dump(scaler, scaler_path)
    print(f"   ✅ Scaler kaydedildi: {scaler_path}")
    
    # İstatistikleri de kaydet
    stats_path = os.path.join(output_dir, 'data_stats.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"   ✅ İstatistikler kaydedildi: {stats_path}")
    
    print("\n" + "✅" * 30)
    print("  VERİ ÖN İŞLEME TAMAMLANDI!")
    print("✅" * 30 + "\n")
    
    return X_train, X_test, y_train, y_test, scaler, new_feature_names, stats


if __name__ == '__main__':
    main()
