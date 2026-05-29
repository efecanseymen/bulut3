<?php
/**
 * =============================================================================
 * PHP ADMIN PANELİ - Raporlama Sayfası
 * =============================================================================
 * Bu dosya ne yapar?
 * - Node.js API'dan model performans verilerini çeker
 * - AWS servis durumunu kontrol eder
 * - HTML tablosu olarak rapor oluşturur
 * 
 * NOT: Bu dosya PHP çalıştırma ortamı gerektirir (XAMPP, WAMP veya php-cli).
 * Projenin ana web arayüzü Node.js üzerinden çalışır.
 * Bu dosya, çok dilli (polyglot) mimariyi göstermek için eklenmiştir.
 * 
 * Çalıştırma: php -S localhost:8080 (php-admin klasöründe)
 * =============================================================================
 */

// Yapılandırma
$API_BASE = "http://localhost:3000";

/**
 * API'dan veri çeken yardımcı fonksiyon
 */
function apiGet($endpoint) {
    $url = $GLOBALS['API_BASE'] . $endpoint;
    
    $context = stream_context_create([
        'http' => [
            'method' => 'GET',
            'timeout' => 5
        ]
    ]);
    
    $response = @file_get_contents($url, false, $context);
    
    if ($response === false) {
        return ['error' => 'API baglantisi kurulamadi'];
    }
    
    return json_decode($response, true);
}

// Verileri çek
$modelData = apiGet('/api/data/models/compare');
$awsStatus = apiGet('/api/aws/status');
$dataStats = apiGet('/api/data/stats');

$timestamp = date('Y-m-d H:i:s');
?>
<!DOCTYPE html>
<html lang="tr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PHP Admin Panel - BP3 Rapor</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Segoe UI', Tahoma, sans-serif;
            background: #1a1a2e; 
            color: #e0e0e0; 
            padding: 40px; 
        }
        h1 { 
            text-align: center; 
            color: #a78bfa; 
            margin-bottom: 8px;
            font-size: 1.8rem;
        }
        .subtitle { 
            text-align: center; 
            color: #888; 
            margin-bottom: 32px; 
            font-size: 0.9rem;
        }
        .card {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 24px;
        }
        .card h2 {
            color: #a78bfa;
            font-size: 1.1rem;
            margin-bottom: 16px;
            padding-bottom: 8px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }
        table {
            width: 100%;
            border-collapse: collapse;
        }
        th {
            text-align: left;
            padding: 10px 12px;
            color: #888;
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        td {
            padding: 10px 12px;
            border-top: 1px solid rgba(255,255,255,0.05);
            font-size: 0.85rem;
        }
        .badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 100px;
            font-size: 0.7rem;
            font-weight: 600;
        }
        .badge-python { background: rgba(59,130,246,0.2); color: #60a5fa; }
        .badge-java { background: rgba(245,158,11,0.2); color: #fbbf24; }
        .badge-best { background: rgba(16,185,129,0.2); color: #34d399; }
        .status-ok { color: #34d399; }
        .status-warn { color: #fbbf24; }
        .status-err { color: #f87171; }
        .stat-row {
            display: flex;
            justify-content: space-between;
            padding: 8px 0;
            border-bottom: 1px solid rgba(255,255,255,0.05);
        }
        .stat-row:last-child { border-bottom: none; }
        .stat-key { color: #888; }
        .stat-val { font-weight: 600; }
        footer {
            text-align: center;
            margin-top: 32px;
            color: #555;
            font-size: 0.8rem;
        }
    </style>
</head>
<body>
    <h1>&#128202; BP3 Admin Rapor Paneli</h1>
    <p class="subtitle">PHP ile olusturulan sunucu tarafli rapor | <?= $timestamp ?></p>

    <!-- AWS Durum -->
    <div class="card">
        <h2>&#9729;&#65039; AWS Servis Durumu</h2>
        <?php if (isset($awsStatus['error'])): ?>
            <p class="status-err">API baglantisi kurulamadi. Node.js sunucusunun calistigindan emin olun.</p>
        <?php else: ?>
            <div class="stat-row">
                <span class="stat-key">Region</span>
                <span class="stat-val"><?= $awsStatus['region'] ?? '-' ?></span>
            </div>
            <div class="stat-row">
                <span class="stat-key">S3 Baglanti</span>
                <span class="stat-val <?= ($awsStatus['s3']['connected'] ?? false) ? 'status-ok' : 'status-err' ?>">
                    <?= ($awsStatus['s3']['connected'] ?? false) ? '● Bagli' : '● Baglanti yok' ?>
                </span>
            </div>
            <div class="stat-row">
                <span class="stat-key">S3 Bucket</span>
                <span class="stat-val"><?= $awsStatus['s3']['bucket'] ?? '-' ?></span>
            </div>
            <div class="stat-row">
                <span class="stat-key">S3 Dosya Sayisi</span>
                <span class="stat-val"><?= count($awsStatus['s3']['files'] ?? []) ?></span>
            </div>
            <div class="stat-row">
                <span class="stat-key">Lambda</span>
                <span class="stat-val <?= ($awsStatus['lambda']['exists'] ?? false) ? 'status-ok' : 'status-warn' ?>">
                    <?= ($awsStatus['lambda']['exists'] ?? false) ? '● Aktif' : '● Kurulmadi' ?>
                </span>
            </div>
        <?php endif; ?>
    </div>

    <!-- Model Karşılaştırma -->
    <div class="card">
        <h2>&#129504; Model Performans Karsilastirmasi</h2>
        <?php if (isset($modelData['all_models'])): ?>
            <table>
                <thead>
                    <tr>
                        <th>Model</th>
                        <th>R² Skoru</th>
                        <th>MAE ($)</th>
                        <th>Platform</th>
                    </tr>
                </thead>
                <tbody>
                    <?php foreach ($modelData['all_models'] as $i => $model): ?>
                        <tr>
                            <td>
                                <?= htmlspecialchars($model['model_name']) ?>
                                <?= $i === 0 ? '<span class="badge badge-best">EN IYI</span>' : '' ?>
                            </td>
                            <td><?= number_format($model['r2'] ?? 0, 4) ?></td>
                            <td>$<?= number_format($model['mae_dollars'] ?? 0, 0, '.', ',') ?></td>
                            <td>
                                <?php $isPython = strpos($model['platform'] ?? '', 'Python') !== false; ?>
                                <span class="badge <?= $isPython ? 'badge-python' : 'badge-java' ?>">
                                    <?= $isPython ? 'Python' : 'Java' ?>
                                </span>
                            </td>
                        </tr>
                    <?php endforeach; ?>
                </tbody>
            </table>
            <p style="margin-top: 12px; color: #888; font-size: 0.8rem;">
                Toplam <?= $modelData['total_models_trained'] ?? 0 ?> model egitildi.
                Python ortalama R²: <?= $modelData['comparison_summary']['python_avg_r2'] ?? '-' ?> |
                Weka ortalama R²: <?= $modelData['comparison_summary']['weka_avg_r2'] ?? '-' ?>
            </p>
        <?php else: ?>
            <p class="status-warn">Model verileri yuklenemedi.</p>
        <?php endif; ?>
    </div>

    <!-- Veri Seti -->
    <div class="card">
        <h2>&#128206; Veri Seti Bilgileri</h2>
        <?php if (!isset($dataStats['error'])): ?>
            <div class="stat-row">
                <span class="stat-key">Veri Seti</span>
                <span class="stat-val"><?= $dataStats['dataset'] ?? 'California Housing' ?></span>
            </div>
            <div class="stat-row">
                <span class="stat-key">Toplam Kayit</span>
                <span class="stat-val"><?= number_format($dataStats['total_records'] ?? 20640) ?></span>
            </div>
            <div class="stat-row">
                <span class="stat-key">Egitim Seti</span>
                <span class="stat-val"><?= number_format($dataStats['train_records'] ?? 16512) ?></span>
            </div>
            <div class="stat-row">
                <span class="stat-key">Test Seti</span>
                <span class="stat-val"><?= number_format($dataStats['test_records'] ?? 4128) ?></span>
            </div>
            <div class="stat-row">
                <span class="stat-key">Ozellik Sayisi</span>
                <span class="stat-val"><?= count($dataStats['feature_names'] ?? []) ?></span>
            </div>
        <?php else: ?>
            <p class="status-warn">Veri seti bilgileri yuklenemedi.</p>
        <?php endif; ?>
    </div>

    <footer>
        <p>BP3 Bulut Bilisim Projesi - PHP Admin Panel &copy; 2026</p>
        <p>Bu rapor PHP <?= phpversion() ?> ile sunucu tarafinda olusturulmustur.</p>
    </footer>
</body>
</html>
