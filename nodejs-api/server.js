/**
 * =============================================================================
 * ANA SUNUCU (Express.js Server)
 * =============================================================================
 * Bu dosya ne yapar?
 * - Express.js web sunucusunu başlatır
 * - API route'larını tanımlar
 * - Statik dosyaları (HTML, CSS, JS) sunar
 * - CORS ayarlarını yapar (farklı domain'lerden erişime izin verir)
 * 
 * Express.js nedir?
 * - Node.js için en popüler web framework
 * - HTTP isteklerini (GET, POST, PUT, DELETE) kolayca yönetir
 * - Middleware sistemi ile esnek mimari sunar
 * - REST API oluşturmak için ideal
 * =============================================================================
 */

const express = require('express');
const cors = require('cors');
const path = require('path');

// .env dosyasından ortam değişkenlerini yükle
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 3000;

// ==================== MIDDLEWARE ====================
// Middleware: İstek sunucuya ulaşmadan önce çalışan ara katmanlar

// JSON body parser - gelen JSON verileri otomatik parse eder
app.use(express.json());

// URL-encoded body parser - form verileri için
app.use(express.urlencoded({ extended: true }));

// CORS - Cross-Origin Resource Sharing
// Farklı portlardan/domainlerden API'ya erişime izin verir
// Örn: Frontend localhost:5500'de, API localhost:3000'de çalışabilir
app.use(cors());

// Statik dosyalar - public klasöründeki HTML/CSS/JS dosyalarını sun
app.use(express.static(path.join(__dirname, 'public')));

// ==================== ROUTES (API Endpoint'leri) ====================

// Tahmin API'ı
const predictRoutes = require('./routes/predict');
app.use('/api/predict', predictRoutes);

// Veri API'ı (model bilgileri, istatistikler)
const dataRoutes = require('./routes/data');
app.use('/api/data', dataRoutes);

// AWS servis API'ı
const awsRoutes = require('./routes/aws');
app.use('/api/aws', awsRoutes);

// ==================== ANA SAYFA ====================

// Ana sayfa - public/index.html'i sun
app.get('/', (req, res) => {
    res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

// Dashboard sayfası
app.get('/dashboard', (req, res) => {
    res.sendFile(path.join(__dirname, 'public', 'dashboard.html'));
});

// Admin paneli
app.get('/admin', (req, res) => {
    res.sendFile(path.join(__dirname, 'public', 'admin.html'));
});

// ==================== HATA YÖNETİMİ ====================

// 404 - Sayfa bulunamadı
app.use((req, res, next) => {
    res.status(404).json({
        error: 'Endpoint bulunamadi',
        path: req.originalUrl,
        method: req.method
    });
});

// 500 - Sunucu hatası
app.use((err, req, res, next) => {
    console.error('Sunucu hatasi:', err.stack);
    res.status(500).json({
        error: 'Sunucu hatasi olustu',
        message: err.message
    });
});

// ==================== SUNUCUYU BAŞLAT ====================

app.listen(PORT, () => {
    console.log('');
    console.log('============================================================');
    console.log('  BP3 - Akilli Ev Fiyat Tahmini API');
    console.log('============================================================');
    console.log(`  Sunucu calisiyor: http://localhost:${PORT}`);
    console.log(`  API Endpoint:     http://localhost:${PORT}/api`);
    console.log(`  Dashboard:        http://localhost:${PORT}/dashboard`);
    console.log(`  Ortam:            ${process.env.NODE_ENV || 'development'}`);
    console.log(`  AWS Region:       ${process.env.AWS_REGION || 'yapilandirilmadi'}`);
    console.log(`  S3 Bucket:        ${process.env.S3_BUCKET || 'yapilandirilmadi'}`);
    console.log('============================================================');
    console.log('');
});

module.exports = app;
