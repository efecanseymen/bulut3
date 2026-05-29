/**
 * =============================================================================
 * WEKA MODEL EGİTİCİ (Weka Model Trainer)
 * =============================================================================
 * Bu dosya ne yapar?
 * - Weka kütüphanesi ile makine öğrenmesi modelleri eğitir
 * - 3 farklı model eğitir:
 *   1. Linear Regression (Doğrusal Regresyon)
 *   2. Random Forest (Rastgele Orman)
 *   3. M5P (Model Ağacı - Weka'ya özgü güçlü bir model)
 * - Her modelin performansını ölçer
 * - Sonuçları JSON dosyasına kaydeder
 * 
 * Weka nedir?
 * - Waikato Üniversitesi'nde geliştirilen Java tabanlı ML kütüphanesi
 * - 1993'ten beri geliştiriliyor, çok olgun ve güvenilir
 * - GUI aracı var (Weka Explorer) ama biz programatik kullanıyoruz
 * - ARFF formatını kullanır (kendi veri formatı)
 * 
 * Python'daki modeller ile karşılaştıracağız!
 * =============================================================================
 */

package com.bulutbilisim;

import weka.core.*;
import weka.core.converters.ArffLoader;
import weka.classifiers.Classifier;
import weka.classifiers.functions.LinearRegression;
import weka.classifiers.trees.REPTree;
import weka.classifiers.trees.M5P;
import weka.classifiers.Evaluation;

import java.io.*;
import java.util.*;

public class WekaModelTrainer {
    
    // Eğitim ve test veri setleri
    private Instances trainData;
    private Instances testData;
    
    // Model sonuçları
    private List<Map<String, Object>> results = new ArrayList<>();
    
    /**
     * ARFF dosyasından veri yükler.
     * 
     * @param arffPath ARFF dosyasının yolu
     * @return Weka Instances nesnesi
     */
    public Instances loadData(String arffPath) throws Exception {
        System.out.println("  Veri yukleniyor: " + arffPath);
        
        ArffLoader loader = new ArffLoader();
        loader.setFile(new File(arffPath));
        Instances data = loader.getDataSet();
        
        // Son sütunu hedef (class) olarak ayarla
        // California Housing'de son sütun = MedHouseVal (ev fiyatı)
        data.setClassIndex(data.numAttributes() - 1);
        
        System.out.println("  Kayit sayisi: " + data.numInstances());
        System.out.println("  Ozellik sayisi: " + (data.numAttributes() - 1));
        System.out.println("  Hedef degisken: " + data.classAttribute().name());
        
        return data;
    }
    
    /**
     * Eğitim ve test verilerini yükler.
     */
    public void loadTrainTestData(String trainArff, String testArff) throws Exception {
        System.out.println("\n============================================================");
        System.out.println("  VERI YUKLEME");
        System.out.println("============================================================");
        
        this.trainData = loadData(trainArff);
        this.testData = loadData(testArff);
        
        // Test verisinin yapısını eğitim verisine uyumlu yap
        this.testData.setClassIndex(this.trainData.classIndex());
    }
    
    /**
     * Verilen modeli eğitir ve değerlendirir.
     * 
     * @param classifier Weka sınıflandırıcı
     * @param modelName Model adı
     * @return Sonuç map'i
     */
    public Map<String, Object> trainAndEvaluate(Classifier classifier, String modelName) throws Exception {
        System.out.println("\n--------------------------------------------------");
        System.out.println("  Model: " + modelName);
        System.out.println("--------------------------------------------------");
        
        long startTime = System.currentTimeMillis();
        
        // Modeli eğit
        System.out.println("  Egitim basliyor...");
        classifier.buildClassifier(trainData);
        
        long trainTime = System.currentTimeMillis() - startTime;
        System.out.println("  Egitim suresi: " + trainTime + " ms");
        
        // Test verisi üzerinde değerlendir
        Evaluation eval = new Evaluation(trainData);
        eval.evaluateModel(classifier, testData);
        
        // Metrikleri hesapla
        double mae = eval.meanAbsoluteError();
        double rmse = eval.rootMeanSquaredError();
        double r2 = eval.correlationCoefficient();
        r2 = r2 * r2; // Korelasyon katsayısının karesi = R²
        
        // Dolar cinsinden hata (fiyatlar 100.000$ biriminde)
        double maeDollars = mae * 100000;
        double rmseDollars = rmse * 100000;
        
        System.out.println("  MAE:  " + String.format("%.4f", mae) + " ($" + String.format("%,.0f", maeDollars) + ")");
        System.out.println("  RMSE: " + String.format("%.4f", rmse) + " ($" + String.format("%,.0f", rmseDollars) + ")");
        System.out.println("  R^2:  " + String.format("%.4f", r2));
        
        // Sonuçları map'e kaydet
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("model_name", modelName);
        result.put("mae", mae);
        result.put("rmse", rmse);
        result.put("r2", r2);
        result.put("mae_dollars", maeDollars);
        result.put("rmse_dollars", rmseDollars);
        result.put("train_time_ms", trainTime);
        result.put("platform", "Java/Weka");
        
        results.add(result);
        
        return result;
    }
    
    /**
     * Tüm Weka modellerini eğitir.
     * 
     * 3 model eğitilir:
     * 1. LinearRegression - Python'daki ile aynı algoritma, Weka implementasyonu
     * 2. RandomForest - 200 ağaç, Python ile karşılaştırılabilir
     * 3. M5P - Weka'ya özgü model ağacı (karar ağacı + linear regression hybrid)
     */
    public void trainAllModels() throws Exception {
        System.out.println("\n============================================================");
        System.out.println("  WEKA MODEL EGITIMI BASLATILIYOR");
        System.out.println("============================================================");
        
        // Model 1: Linear Regression
        LinearRegression lr = new LinearRegression();
        lr.setOptions(new String[]{"-S", "0"}); // Attribute selection: None
        trainAndEvaluate(lr, "Weka Linear Regression");
        
        // Model 2: REPTree (Regression Tree - Weka 3.6 RandomForest regresyon desteklemiyor)
        REPTree rt = new REPTree();
        rt.setMaxDepth(15);
        trainAndEvaluate(rt, "Weka REPTree");
        
        // Model 3: M5P (Model Tree)
        // M5P: Karar ağacı + her yaprakta linear regression
        // Bu Weka'ya özgü güçlü bir model
        M5P m5p = new M5P();
        m5p.setMinNumInstances(4);
        trainAndEvaluate(m5p, "Weka M5P (Model Tree)");
        
        // Özet tablo
        System.out.println("\n============================================================");
        System.out.println("  WEKA MODEL EGITIM OZETI");
        System.out.println("============================================================");
        System.out.println(String.format("  %-30s %8s %8s %8s %12s", "Model", "MAE", "RMSE", "R^2", "MAE ($)"));
        System.out.println("  ----------------------------------------------------------------------");
        
        Map<String, Object> best = null;
        double bestR2 = -1;
        
        for (Map<String, Object> r : results) {
            System.out.println(String.format("  %-30s %8.4f %8.4f %8.4f $%10,.0f",
                r.get("model_name"),
                (double) r.get("mae"),
                (double) r.get("rmse"),
                (double) r.get("r2"),
                (double) r.get("mae_dollars")));
            
            if ((double) r.get("r2") > bestR2) {
                bestR2 = (double) r.get("r2");
                best = r;
            }
        }
        
        System.out.println("\n  En iyi Weka modeli: " + best.get("model_name") + " (R^2 = " + String.format("%.4f", bestR2) + ")");
    }
    
    /**
     * Sonuçları JSON dosyasına kaydeder.
     */
    public void saveResults(String outputPath) throws IOException {
        System.out.println("\n  Sonuclar kaydediliyor: " + outputPath);
        
        // Basit JSON oluşturma (harici kütüphane olmadan)
        StringBuilder json = new StringBuilder();
        json.append("{\n");
        json.append("  \"platform\": \"Java/Weka\",\n");
        json.append("  \"models\": [\n");
        
        for (int i = 0; i < results.size(); i++) {
            Map<String, Object> r = results.get(i);
            json.append("    {\n");
            json.append("      \"model_name\": \"" + r.get("model_name") + "\",\n");
            json.append("      \"mae\": " + r.get("mae") + ",\n");
            json.append("      \"rmse\": " + r.get("rmse") + ",\n");
            json.append("      \"r2\": " + r.get("r2") + ",\n");
            json.append("      \"mae_dollars\": " + r.get("mae_dollars") + ",\n");
            json.append("      \"rmse_dollars\": " + r.get("rmse_dollars") + ",\n");
            json.append("      \"train_time_ms\": " + r.get("train_time_ms") + "\n");
            json.append("    }");
            if (i < results.size() - 1) json.append(",");
            json.append("\n");
        }
        
        json.append("  ]\n");
        json.append("}\n");
        
        PrintWriter writer = new PrintWriter(new FileWriter(outputPath));
        writer.print(json.toString());
        writer.close();
        
        System.out.println("  Sonuclar kaydedildi!");
    }
    
    /**
     * Getter for results
     */
    public List<Map<String, Object>> getResults() {
        return results;
    }
    
    /**
     * Ana fonksiyon
     */
    public static void main(String[] args) {
        try {
            WekaModelTrainer trainer = new WekaModelTrainer();
            
            String basePath = System.getProperty("user.dir");
            String dataDir = basePath + File.separator + "data";
            
            // Önce CSV'leri ARFF'e dönüştür
            String pythonDataDir = basePath + File.separator + ".." + File.separator + "python-ml" + File.separator + "data";
            new File(dataDir).mkdirs();
            
            // Full veri seti
            DataConverter.csvToArff(
                pythonDataDir + File.separator + "housing_full.csv",
                dataDir + File.separator + "housing_full.arff",
                "california_housing"
            );
            
            // Eğitim seti
            DataConverter.csvToArff(
                pythonDataDir + File.separator + "housing_train.csv",
                dataDir + File.separator + "housing_train.arff",
                "california_housing_train"
            );
            
            // Test seti
            DataConverter.csvToArff(
                pythonDataDir + File.separator + "housing_test.csv",
                dataDir + File.separator + "housing_test.arff",
                "california_housing_test"
            );
            
            // Veriyi yükle
            trainer.loadTrainTestData(
                dataDir + File.separator + "housing_train.arff",
                dataDir + File.separator + "housing_test.arff"
            );
            
            // Modelleri eğit
            trainer.trainAllModels();
            
            // Sonuçları kaydet
            trainer.saveResults(dataDir + File.separator + "weka_results.json");
            
            System.out.println("\n  WEKA MODEL EGITIMI TAMAMLANDI!");
            
        } catch (Exception e) {
            System.out.println("HATA: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
