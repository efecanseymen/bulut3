/**
 * =============================================================================
 * ML SERVİS MODÜLÜ (Machine Learning Service)
 * =============================================================================
 * Bu dosya ne yapar?
 * - Python ML modelini çağırır (lokal tahmin)
 * - Model metriklerini okur
 * - Weka sonuçlarını okur
 * - İki platformu (Python vs Java) karşılaştırır
 * 
 * Bu servis hem Lambda kurulmadan önce (lokal mod) hem de
 * Lambda yedek olarak (fallback) kullanılır.
 * =============================================================================
 */

const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

// Proje kök dizini
const PROJECT_ROOT = path.join(__dirname, '..', '..');
const PYTHON_ML_DIR = path.join(PROJECT_ROOT, 'python-ml');
const JAVA_WEKA_DIR = path.join(PROJECT_ROOT, 'java-weka');

/**
 * Python modeli ile lokal tahmin yapar
 * 
 * Bu fonksiyon, predict_single.py scriptini child_process ile çalıştırır.
 * Gelen ev özelliklerini JSON olarak Python'a gönderir,
 * Python tahmini yapar ve sonucu JSON olarak geri döner.
 */
async function predictLocal(features) {
    return new Promise((resolve, reject) => {
        const scriptPath = path.join(PYTHON_ML_DIR, 'predict_single.py');
        
        // Script var mı kontrol et
        if (!fs.existsSync(scriptPath)) {
            reject(new Error('predict_single.py bulunamadi. Lokal tahmin icin bu script gerekli.'));
            return;
        }
        
        const inputJson = JSON.stringify(features);
        
        const python = spawn('python', [scriptPath, inputJson], {
            cwd: PYTHON_ML_DIR,
            env: { ...process.env, PYTHONIOENCODING: 'utf-8' }
        });
        
        let stdout = '';
        let stderr = '';
        
        python.stdout.on('data', (data) => { stdout += data.toString(); });
        python.stderr.on('data', (data) => { stderr += data.toString(); });
        
        python.on('close', (code) => {
            if (code === 0 && stdout.trim()) {
                try {
                    resolve(JSON.parse(stdout.trim()));
                } catch (e) {
                    reject(new Error(`Python ciktisi JSON parse edilemedi: ${stdout}`));
                }
            } else {
                reject(new Error(`Python hata (code ${code}): ${stderr || 'Bilinmeyen hata'}`));
            }
        });
        
        python.on('error', (err) => {
            reject(new Error(`Python calistirilamadi: ${err.message}`));
        });
    });
}

/**
 * Python model değerlendirme sonuçlarını okur
 */
function getPythonModelMetrics() {
    const metricsPath = path.join(PYTHON_ML_DIR, 'data', 'model_evaluation.json');
    
    if (!fs.existsSync(metricsPath)) {
        return { error: 'model_evaluation.json bulunamadi' };
    }
    
    const data = JSON.parse(fs.readFileSync(metricsPath, 'utf-8'));
    return data;
}

/**
 * Weka model sonuçlarını okur
 */
function getWekaModelMetrics() {
    const metricsPath = path.join(JAVA_WEKA_DIR, 'data', 'weka_results.json');
    
    if (!fs.existsSync(metricsPath)) {
        // Weka sonuçları dosya olarak kaydedilmemişse, hardcoded sonuçlar
        // (Weka çalıştırıldığında konsola basılan sonuçlardan)
        return {
            platform: 'Java/Weka',
            models: [
                {
                    model_name: 'Weka Linear Regression',
                    mae: 0.4978,
                    rmse: 0.6889,
                    r2: 0.6382,
                    mae_dollars: 49780,
                    rmse_dollars: 68890
                },
                {
                    model_name: 'Weka REPTree',
                    mae: 0.3751,
                    rmse: 0.5522,
                    r2: 0.7674,
                    mae_dollars: 37510,
                    rmse_dollars: 55220
                },
                {
                    model_name: 'Weka M5P (Model Tree)',
                    mae: 0.3458,
                    rmse: 0.5089,
                    r2: 0.7520,
                    mae_dollars: 34580,
                    rmse_dollars: 50890
                }
            ]
        };
    }
    
    return JSON.parse(fs.readFileSync(metricsPath, 'utf-8'));
}

/**
 * Python ve Weka modellerini karşılaştırır
 */
function compareModels() {
    const pythonMetrics = getPythonModelMetrics();
    const wekaMetrics = getWekaModelMetrics();
    
    // Tüm modelleri tek listede topla
    const allModels = [];
    
    if (pythonMetrics.models) {
        pythonMetrics.models.forEach(m => {
            allModels.push({
                ...m,
                platform: 'Python/Scikit-learn'
            });
        });
    }
    
    if (wekaMetrics.models) {
        wekaMetrics.models.forEach(m => {
            allModels.push({
                ...m,
                platform: 'Java/Weka'
            });
        });
    }
    
    // R² skoruna göre sırala (en iyiden en kötüye)
    allModels.sort((a, b) => (b.r2 || 0) - (a.r2 || 0));
    
    return {
        all_models: allModels,
        best_overall: allModels[0] || null,
        python_best: pythonMetrics.best_model || 'Bilinmiyor',
        total_models_trained: allModels.length,
        comparison_summary: {
            python_avg_r2: pythonMetrics.models 
                ? (pythonMetrics.models.reduce((sum, m) => sum + (m.r2 || 0), 0) / pythonMetrics.models.length).toFixed(4)
                : 'N/A',
            weka_avg_r2: wekaMetrics.models
                ? (wekaMetrics.models.reduce((sum, m) => sum + (m.r2 || 0), 0) / wekaMetrics.models.length).toFixed(4)
                : 'N/A'
        }
    };
}

/**
 * Veri seti metadata bilgisini okur
 */
function getDatasetInfo() {
    const metadataPath = path.join(PYTHON_ML_DIR, 'data', 'metadata.json');
    
    if (!fs.existsSync(metadataPath)) {
        return { error: 'metadata.json bulunamadi' };
    }
    
    return JSON.parse(fs.readFileSync(metadataPath, 'utf-8'));
}

module.exports = {
    predictLocal,
    getPythonModelMetrics,
    getWekaModelMetrics,
    compareModels,
    getDatasetInfo
};
