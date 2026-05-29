/**
 * =============================================================================
 * VERİ DÖNÜŞTÜRÜCÜ (Data Converter) - CSV → ARFF
 * =============================================================================
 * Bu dosya ne yapar?
 * - Python'un oluşturduğu CSV dosyasını okur
 * - Weka'nın kullandığı ARFF (Attribute-Relation File Format) formatına dönüştürür
 * 
 * ARFF formatı nedir?
 * - Weka'nın kendi veri formatı
 * - Dosyanın başında özellik tanımları (attribute) bulunur
 * - Ardından veriler gelir
 * - Örnek:
 *   @relation housing
 *   @attribute MedInc numeric
 *   @attribute HouseAge numeric
 *   @data
 *   8.3252,41,...
 * 
 * Neden bu dönüşüm gerekli?
 * - Weka doğrudan CSV okuyabilir ama ARFF daha güvenilir
 * - ARFF'de veri tipleri açıkça belirtilir
 * - Eksik veri işaretleme daha kolay
 * =============================================================================
 */

package com.bulutbilisim;

import java.io.*;
import java.util.*;

public class DataConverter {
    
    /**
     * CSV dosyasını ARFF formatına dönüştürür.
     * 
     * @param csvPath  Girdi CSV dosyasının yolu
     * @param arffPath Çıktı ARFF dosyasının yolu
     * @param relationName ARFF relation adı
     * @throws IOException Dosya okuma/yazma hatası
     */
    public static void csvToArff(String csvPath, String arffPath, String relationName) throws IOException {
        System.out.println("============================================================");
        System.out.println("  CSV -> ARFF Donusumu Baslatiliyor");
        System.out.println("============================================================");
        System.out.println("  Girdi:  " + csvPath);
        System.out.println("  Cikti:  " + arffPath);
        
        // CSV dosyasını oku
        BufferedReader reader = new BufferedReader(new FileReader(csvPath));
        
        // İlk satır: sütun isimleri (header)
        String headerLine = reader.readLine();
        if (headerLine == null) {
            throw new IOException("CSV dosyasi bos!");
        }
        
        String[] headers = headerLine.split(",");
        System.out.println("  Ozellik sayisi: " + headers.length);
        
        // Tüm veri satırlarını oku
        List<String> dataLines = new ArrayList<>();
        String line;
        while ((line = reader.readLine()) != null) {
            if (!line.trim().isEmpty()) {
                dataLines.add(line);
            }
        }
        reader.close();
        
        System.out.println("  Kayit sayisi: " + dataLines.size());
        
        // ARFF dosyasını yaz
        PrintWriter writer = new PrintWriter(new FileWriter(arffPath));
        
        // 1. İlişki adı (Relation name)
        writer.println("@relation " + relationName);
        writer.println();
        
        // 2. Özellik tanımları (Attributes)
        // Tüm özellikler numerik (sayısal)
        for (String header : headers) {
            writer.println("@attribute " + header.trim() + " numeric");
        }
        writer.println();
        
        // 3. Veri bölümü
        writer.println("@data");
        for (String dataLine : dataLines) {
            writer.println(dataLine);
        }
        
        writer.close();
        
        System.out.println("  ARFF dosyasi basariyla olusturuldu!");
        System.out.println("  Dosya boyutu: " + new File(arffPath).length() / 1024 + " KB");
        System.out.println("============================================================");
    }
    
    /**
     * Ana fonksiyon - CSV dosyalarını ARFF'e dönüştürür
     */
    public static void main(String[] args) {
        try {
            // Proje kök dizinini belirle
            String basePath = System.getProperty("user.dir");
            String dataDir = basePath + File.separator + ".." + File.separator + "python-ml" + File.separator + "data";
            String outputDir = basePath + File.separator + "data";
            
            // Çıktı klasörünü oluştur
            new File(outputDir).mkdirs();
            
            // Tam veri setini dönüştür
            String csvFull = dataDir + File.separator + "housing_full.csv";
            String arffFull = outputDir + File.separator + "housing_full.arff";
            
            if (new File(csvFull).exists()) {
                csvToArff(csvFull, arffFull, "california_housing");
                System.out.println("  housing_full.arff olusturuldu");
            } else {
                System.out.println("  HATA: CSV dosyasi bulunamadi: " + csvFull);
                System.out.println("  Once Python ML pipeline'ini calistirin!");
            }
            
            // Eğitim setini dönüştür
            String csvTrain = dataDir + File.separator + "housing_train.csv";
            String arffTrain = outputDir + File.separator + "housing_train.arff";
            
            if (new File(csvTrain).exists()) {
                csvToArff(csvTrain, arffTrain, "california_housing_train");
                System.out.println("  housing_train.arff olusturuldu");
            }
            
            // Test setini dönüştür
            String csvTest = dataDir + File.separator + "housing_test.csv";
            String arffTest = outputDir + File.separator + "housing_test.arff";
            
            if (new File(csvTest).exists()) {
                csvToArff(csvTest, arffTest, "california_housing_test");
                System.out.println("  housing_test.arff olusturuldu");
            }
            
        } catch (Exception e) {
            System.out.println("HATA: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
