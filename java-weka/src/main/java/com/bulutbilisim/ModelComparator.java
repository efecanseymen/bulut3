/**
 * =============================================================================
 * MODEL KARŞILAŞTIRICI (Model Comparator)
 * =============================================================================
 * Bu dosya ne yapar?
 * - Python (Scikit-learn) ve Java (Weka) model sonuçlarını karşılaştırır
 * - Her iki platformun sonuçlarını yan yana gösterir
 * - Karşılaştırma tablosu oluşturur
 * - Sonuçları JSON olarak kaydeder
 * 
 * Neden karşılaştırma yapıyoruz?
 * - Aynı algoritmaların farklı implementasyonlarının performansını görüyoruz
 * - Python vs Java ML ekosistemini değerlendiriyoruz
 * - Proje raporu için zengin karşılaştırma verisi oluşturuyoruz
 * =============================================================================
 */

package com.bulutbilisim;

import java.io.*;
import java.util.*;

public class ModelComparator {
    
    /**
     * Python model sonuçlarını JSON dosyasından okur.
     * Basit JSON parser (harici kütüphane olmadan).
     */
    public static List<Map<String, String>> readPythonResults(String jsonPath) throws IOException {
        List<Map<String, String>> models = new ArrayList<>();
        
        BufferedReader reader = new BufferedReader(new FileReader(jsonPath));
        StringBuilder content = new StringBuilder();
        String line;
        while ((line = reader.readLine()) != null) {
            content.append(line.trim());
        }
        reader.close();
        
        String json = content.toString();
        
        // Basit parsing: "model_name": "...", "mae": ..., "rmse": ..., "r2": ...
        String[] modelBlocks = json.split("\\{");
        
        for (String block : modelBlocks) {
            if (block.contains("model_name")) {
                Map<String, String> model = new LinkedHashMap<>();
                
                // model_name
                String name = extractJsonValue(block, "model_name");
                if (name != null) model.put("model_name", name);
                
                // mae
                String mae = extractJsonNumber(block, "mae");
                if (mae != null) model.put("mae", mae);
                
                // rmse
                String rmse = extractJsonNumber(block, "rmse");
                if (rmse != null) model.put("rmse", rmse);
                
                // r2
                String r2 = extractJsonNumber(block, "r2");
                if (r2 != null) model.put("r2", r2);
                
                // mae_dollars
                String maeDollars = extractJsonNumber(block, "mae_dollars");
                if (maeDollars != null) model.put("mae_dollars", maeDollars);
                
                if (!model.isEmpty() && model.containsKey("model_name")) {
                    model.put("platform", "Python/Scikit-learn");
                    models.add(model);
                }
            }
        }
        
        return models;
    }
    
    /**
     * JSON'dan string değer çıkarır.
     */
    private static String extractJsonValue(String json, String key) {
        String pattern = "\"" + key + "\"\\s*:\\s*\"";
        int keyIdx = json.indexOf("\"" + key + "\"");
        if (keyIdx < 0) return null;
        
        int valueStart = json.indexOf("\"", keyIdx + key.length() + 2) + 1;
        int valueEnd = json.indexOf("\"", valueStart);
        
        if (valueStart > 0 && valueEnd > valueStart) {
            return json.substring(valueStart, valueEnd);
        }
        return null;
    }
    
    /**
     * JSON'dan sayısal değer çıkarır.
     */
    private static String extractJsonNumber(String json, String key) {
        String searchKey = "\"" + key + "\"";
        int keyIdx = json.indexOf(searchKey);
        if (keyIdx < 0) return null;
        
        int colonIdx = json.indexOf(":", keyIdx + searchKey.length());
        if (colonIdx < 0) return null;
        
        // Sayının başlangıcını bul
        int start = colonIdx + 1;
        while (start < json.length() && (json.charAt(start) == ' ' || json.charAt(start) == '\t')) {
            start++;
        }
        
        // Sayının sonunu bul
        int end = start;
        while (end < json.length() && (Character.isDigit(json.charAt(end)) || json.charAt(end) == '.' || json.charAt(end) == '-' || json.charAt(end) == 'E' || json.charAt(end) == 'e' || json.charAt(end) == '+')) {
            end++;
        }
        
        if (end > start) {
            return json.substring(start, end);
        }
        return null;
    }
    
    /**
     * Python ve Weka sonuçlarını karşılaştırır.
     */
    public static void compareResults(String pythonJsonPath, List<Map<String, Object>> wekaResults) throws IOException {
        System.out.println("\n============================================================");
        System.out.println("  PYTHON vs JAVA/WEKA MODEL KARSILASTIRMASI");
        System.out.println("============================================================");
        
        // Python sonuçlarını oku
        List<Map<String, String>> pythonModels = readPythonResults(pythonJsonPath);
        
        // Başlık
        System.out.println(String.format("\n  %-35s %-15s %8s %8s %8s", 
            "Model", "Platform", "MAE", "RMSE", "R^2"));
        System.out.println("  " + "-".repeat(80));
        
        // Python sonuçlarını yazdır
        for (Map<String, String> model : pythonModels) {
            System.out.println(String.format("  %-35s %-15s %8s %8s %8s",
                model.getOrDefault("model_name", "?"),
                "Python/sklearn",
                formatNumber(model.getOrDefault("mae", "?")),
                formatNumber(model.getOrDefault("rmse", "?")),
                formatNumber(model.getOrDefault("r2", "?"))));
        }
        
        System.out.println("  " + "-".repeat(80));
        
        // Weka sonuçlarını yazdır
        for (Map<String, Object> model : wekaResults) {
            System.out.println(String.format("  %-35s %-15s %8.4f %8.4f %8.4f",
                model.get("model_name"),
                "Java/Weka",
                (double) model.get("mae"),
                (double) model.get("rmse"),
                (double) model.get("r2")));
        }
        
        System.out.println("  " + "-".repeat(80));
        
        // Genel değerlendirme
        System.out.println("\n  DEGERLENDIRME:");
        System.out.println("  - Ayni algoritmalar farkli platformlarda benzer sonuclar verir");
        System.out.println("  - Kucuk farklar implementasyon detaylarindan kaynaklanir");
        System.out.println("  - Python/Scikit-learn daha hizli gelistirme imkani sunar");
        System.out.println("  - Java/Weka daha buyuk veri setlerinde avantajli olabilir");
    }
    
    /**
     * Sayıyı formatlar.
     */
    private static String formatNumber(String num) {
        try {
            double d = Double.parseDouble(num);
            return String.format("%.4f", d);
        } catch (NumberFormatException e) {
            return num;
        }
    }
    
    /**
     * Karşılaştırma sonuçlarını JSON olarak kaydeder.
     */
    public static void saveComparison(String outputPath, 
                                       List<Map<String, String>> pythonResults, 
                                       List<Map<String, Object>> wekaResults) throws IOException {
        StringBuilder json = new StringBuilder();
        json.append("{\n");
        json.append("  \"comparison\": \"Python vs Java/Weka Model Karsilastirmasi\",\n");
        json.append("  \"python_models\": [\n");
        
        for (int i = 0; i < pythonResults.size(); i++) {
            Map<String, String> r = pythonResults.get(i);
            json.append("    {");
            json.append("\"model_name\": \"" + r.getOrDefault("model_name", "") + "\", ");
            json.append("\"mae\": " + r.getOrDefault("mae", "0") + ", ");
            json.append("\"rmse\": " + r.getOrDefault("rmse", "0") + ", ");
            json.append("\"r2\": " + r.getOrDefault("r2", "0") + ", ");
            json.append("\"platform\": \"Python/Scikit-learn\"");
            json.append("}");
            if (i < pythonResults.size() - 1) json.append(",");
            json.append("\n");
        }
        
        json.append("  ],\n");
        json.append("  \"weka_models\": [\n");
        
        for (int i = 0; i < wekaResults.size(); i++) {
            Map<String, Object> r = wekaResults.get(i);
            json.append("    {");
            json.append("\"model_name\": \"" + r.get("model_name") + "\", ");
            json.append("\"mae\": " + r.get("mae") + ", ");
            json.append("\"rmse\": " + r.get("rmse") + ", ");
            json.append("\"r2\": " + r.get("r2") + ", ");
            json.append("\"platform\": \"Java/Weka\"");
            json.append("}");
            if (i < wekaResults.size() - 1) json.append(",");
            json.append("\n");
        }
        
        json.append("  ]\n");
        json.append("}\n");
        
        PrintWriter writer = new PrintWriter(new FileWriter(outputPath));
        writer.print(json.toString());
        writer.close();
        
        System.out.println("\n  Karsilastirma sonuclari kaydedildi: " + outputPath);
    }
    
    /**
     * Ana fonksiyon
     */
    public static void main(String[] args) {
        try {
            String basePath = System.getProperty("user.dir");
            
            // Önce Weka modellerini eğit
            WekaModelTrainer trainer = new WekaModelTrainer();
            
            String dataDir = basePath + File.separator + "data";
            String pythonDataDir = basePath + File.separator + ".." + File.separator + "python-ml" + File.separator + "data";
            
            new File(dataDir).mkdirs();
            
            // CSV -> ARFF dönüştürme
            DataConverter.csvToArff(
                pythonDataDir + File.separator + "housing_full.csv",
                dataDir + File.separator + "housing_full.arff",
                "california_housing"
            );
            DataConverter.csvToArff(
                pythonDataDir + File.separator + "housing_train.csv",
                dataDir + File.separator + "housing_train.arff",
                "california_housing_train"
            );
            DataConverter.csvToArff(
                pythonDataDir + File.separator + "housing_test.csv",
                dataDir + File.separator + "housing_test.arff",
                "california_housing_test"
            );
            
            // Weka modelleri eğit
            trainer.loadTrainTestData(
                dataDir + File.separator + "housing_train.arff",
                dataDir + File.separator + "housing_test.arff"
            );
            trainer.trainAllModels();
            trainer.saveResults(dataDir + File.separator + "weka_results.json");
            
            // Python sonuçlarıyla karşılaştır
            String pythonEvalPath = pythonDataDir + File.separator + "model_evaluation.json";
            if (new File(pythonEvalPath).exists()) {
                List<Map<String, String>> pythonResults = readPythonResults(pythonEvalPath);
                compareResults(pythonEvalPath, trainer.getResults());
                saveComparison(dataDir + File.separator + "comparison_results.json", pythonResults, trainer.getResults());
            } else {
                System.out.println("  Python sonuc dosyasi bulunamadi. Karsilastirma atlanıyor.");
            }
            
            System.out.println("\n============================================================");
            System.out.println("  TUM ISLEMLER TAMAMLANDI!");
            System.out.println("============================================================");
            
        } catch (Exception e) {
            System.out.println("HATA: " + e.getMessage());
            e.printStackTrace();
        }
    }
}
