/**
 * =============================================================================
 * ANA UYGULAMA JAVASCRIPT DOSYASI
 * =============================================================================
 * Bu dosya ne yapar?
 * - Tahmin formunu yönetir
 * - API'ya istek gönderir ve sonuçları gösterir
 * - Model karşılaştırma tablosunu doldurur
 * - AWS durum bilgilerini kontrol eder
 * - Toast bildirimlerini gösterir
 * =============================================================================
 */

// API base URL
const API_BASE = '';

// ==================== SAYFA YÜKLENDİĞİNDE ====================
document.addEventListener('DOMContentLoaded', () => {
    initRangeSliders();
    loadModelComparison();
    checkAWSStatus();
    initPredictionForm();
});

// ==================== RANGE SLIDER ====================
function initRangeSliders() {
    const sliders = document.querySelectorAll('input[type="range"]');
    sliders.forEach(slider => {
        const valueDisplay = document.getElementById(slider.id + 'Value');
        if (valueDisplay) {
            valueDisplay.textContent = slider.value;
            slider.addEventListener('input', () => {
                valueDisplay.textContent = slider.value;
            });
        }
    });
}

// ==================== TAHMİN FORMU ====================
function initPredictionForm() {
    const form = document.getElementById('predictForm');
    if (!form) return;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const btn = document.getElementById('predictBtn');
        const originalText = btn.innerHTML;
        btn.innerHTML = '<span class="spinner"></span> Tahmin yapiliyor...';
        btn.disabled = true;

        try {
            // Form verilerini topla
            const features = {
                MedInc: parseFloat(document.getElementById('MedInc').value),
                HouseAge: parseFloat(document.getElementById('HouseAge').value),
                AveRooms: parseFloat(document.getElementById('AveRooms').value),
                AveBedrms: parseFloat(document.getElementById('AveBedrms').value),
                Population: parseFloat(document.getElementById('Population').value),
                AveOccup: parseFloat(document.getElementById('AveOccup').value),
                Latitude: parseFloat(document.getElementById('Latitude').value),
                Longitude: parseFloat(document.getElementById('Longitude').value)
            };

            // API'ya gönder
            const response = await fetch(`${API_BASE}/api/predict`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(features)
            });

            const data = await response.json();

            if (response.ok && data.status === 'SUCCESS') {
                showResult(data);
                showToast('Tahmin basarili!', 'success');
            } else {
                throw new Error(data.error || 'Tahmin yapilamadi');
            }

        } catch (error) {
            console.error('Tahmin hatasi:', error);
            showToast(`Hata: ${error.message}`, 'error');
        } finally {
            btn.innerHTML = originalText;
            btn.disabled = false;
        }
    });
}

// ==================== SONUÇ GÖSTERİMİ ====================
function showResult(data) {
    const container = document.getElementById('resultContainer');
    container.classList.add('visible');

    // Fiyat
    const pred = data.prediction;
    document.getElementById('resultPrice').textContent = pred.price_formatted;
    document.getElementById('resultRaw').textContent = 
        `Ham deger: ${pred.raw_value} (x $100,000)`;

    // Model bilgisi
    document.getElementById('resultModel').textContent = 
        data.model_info ? data.model_info.name : 'Gradient Boosting';
    
    // Kaynak (Lambda veya Lokal)
    const source = data.source || 'unknown';
    const sourceMap = {
        'aws-lambda': 'AWS Lambda',
        'local-python': 'Lokal Python',
        'unknown': 'Bilinmiyor'
    };
    document.getElementById('resultSource').textContent = sourceMap[source] || source;

    // Engineered features
    if (data.engineered_features) {
        document.getElementById('resultBedroom').textContent = 
            data.engineered_features.BedroomRatio;
        document.getElementById('resultDist').textContent = 
            data.engineered_features.DistToSF + ' derece';
    }

    // Sonuç bölümüne kaydır
    container.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ==================== MODEL KARŞILAŞTIRMA ====================
async function loadModelComparison() {
    try {
        const response = await fetch(`${API_BASE}/api/data/models/compare`);
        
        if (!response.ok) throw new Error('Model verileri alinamadi');
        
        const data = await response.json();
        
        // Metrik kartlarını güncelle
        if (data.total_models_trained) {
            document.getElementById('metricModels').textContent = data.total_models_trained;
        }
        if (data.best_overall) {
            document.getElementById('metricBestR2').textContent = 
                (data.best_overall.r2 || 0).toFixed(3);
        }

        // Tabloyu doldur
        const tbody = document.getElementById('modelTableBody');
        tbody.innerHTML = '';

        if (data.all_models && data.all_models.length > 0) {
            data.all_models.forEach((model, index) => {
                const isPython = model.platform && model.platform.includes('Python');
                const platformClass = isPython ? 'python' : 'java';
                const platformLabel = isPython ? 'Python' : 'Java';
                const isBest = index === 0;
                const r2 = model.r2 || 0;
                const r2Percent = (r2 * 100).toFixed(0);
                
                let r2Class = 'poor';
                if (r2 >= 0.8) r2Class = 'excellent';
                else if (r2 >= 0.7) r2Class = 'good';
                else if (r2 >= 0.5) r2Class = 'fair';

                const row = document.createElement('tr');
                row.innerHTML = `
                    <td>
                        <span class="model-name">${model.model_name}</span>
                        ${isBest ? '<span class="best-badge">EN IYI</span>' : ''}
                    </td>
                    <td>
                        <div>${r2.toFixed(4)}</div>
                        <div class="r2-bar">
                            <div class="fill ${r2Class}" style="width: ${r2Percent}%"></div>
                        </div>
                    </td>
                    <td>$${(model.mae_dollars || 0).toLocaleString('en-US', {maximumFractionDigits: 0})}</td>
                    <td><span class="platform-badge ${platformClass}">${platformLabel}</span></td>
                `;
                tbody.appendChild(row);
            });
        }

    } catch (error) {
        console.error('Model verisi yuklenemedi:', error);
        // Statik veri göster
        showStaticModels();
    }
}

function showStaticModels() {
    const models = [
        { name: 'Gradient Boosting', r2: 0.8457, mae: 29699, platform: 'python', best: true },
        { name: 'Random Forest', r2: 0.8124, mae: 31994, platform: 'python', best: false },
        { name: 'Weka M5P', r2: 0.7520, mae: 34580, platform: 'java', best: false },
        { name: 'Weka REPTree', r2: 0.7674, mae: 37510, platform: 'java', best: false },
        { name: 'Linear Regression', r2: 0.6521, mae: 48588, platform: 'python', best: false },
        { name: 'Weka Linear Reg.', r2: 0.6382, mae: 49780, platform: 'java', best: false }
    ];

    const tbody = document.getElementById('modelTableBody');
    tbody.innerHTML = '';

    models.forEach(m => {
        const r2Pct = (m.r2 * 100).toFixed(0);
        let r2Class = m.r2 >= 0.8 ? 'excellent' : m.r2 >= 0.7 ? 'good' : 'fair';
        
        const row = document.createElement('tr');
        row.innerHTML = `
            <td>
                <span class="model-name">${m.name}</span>
                ${m.best ? '<span class="best-badge">EN IYI</span>' : ''}
            </td>
            <td>
                <div>${m.r2.toFixed(4)}</div>
                <div class="r2-bar"><div class="fill ${r2Class}" style="width: ${r2Pct}%"></div></div>
            </td>
            <td>$${m.mae.toLocaleString('en-US')}</td>
            <td><span class="platform-badge ${m.platform}">${m.platform === 'python' ? 'Python' : 'Java'}</span></td>
        `;
        tbody.appendChild(row);
    });
}

// ==================== AWS DURUM KONTROLÜ ====================
async function checkAWSStatus() {
    try {
        const response = await fetch(`${API_BASE}/api/aws/status`);
        
        if (!response.ok) throw new Error('AWS durumu alinamadi');
        
        const data = await response.json();

        // S3 durumu
        const dotS3 = document.getElementById('dotS3');
        const awsBucket = document.getElementById('awsBucket');
        if (data.s3 && data.s3.connected) {
            dotS3.classList.add('active');
            awsBucket.textContent = data.s3.bucket + ' (bagli)';
        } else {
            dotS3.classList.add('warning');
            awsBucket.textContent = 'Baglantilamadi';
        }

        // Lambda durumu
        const dotLambda = document.getElementById('dotLambda');
        const awsLambda = document.getElementById('awsLambda');
        if (data.lambda && data.lambda.exists) {
            dotLambda.classList.add('active');
            awsLambda.textContent = data.lambda.name + ' (aktif)';
        } else {
            dotLambda.classList.add('warning');
            awsLambda.textContent = 'Henuz kurulmadi';
        }

        // Region
        document.getElementById('awsRegion').textContent = data.region || '--';

    } catch (error) {
        console.log('AWS durum kontrolu yapilamadi (normal - AWS henuz yapilandirilmamis olabilir)');
        
        document.getElementById('dotS3').classList.add('warning');
        document.getElementById('dotLambda').classList.add('warning');
        document.getElementById('awsBucket').textContent = 'Yapilandirilmadi';
        document.getElementById('awsLambda').textContent = 'Yapilandirilmadi';
        document.getElementById('awsRegion').textContent = '--';
    }
}

// ==================== TOAST BİLDİRİMLERİ ====================
function showToast(message, type = 'info') {
    const container = document.getElementById('toastContainer');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(40px)';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}
