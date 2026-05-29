/**
 * =============================================================================
 * VERİ API ROUTE'LARI (Data Endpoints)
 * =============================================================================
 * Bu dosya ne yapar?
 * - GET /api/data/stats          → Veri seti istatistikleri
 * - GET /api/data/models         → Model performans sonuçları
 * - GET /api/data/models/compare → Python vs Java karşılaştırma
 * - GET /api/data/features       → Özellik listesi ve açıklamaları
 * =============================================================================
 */

const express = require('express');
const router = express.Router();
const mlService = require('../services/mlService');

/**
 * GET /api/data/stats
 * Veri seti hakkında genel bilgiler döner
 */
router.get('/stats', (req, res) => {
    try {
        const datasetInfo = mlService.getDatasetInfo();
        
        res.json({
            dataset: 'California Housing',
            description: 'Kaliforniya eyaletindeki bolgelerin medyan ev fiyatlari',
            source: 'Scikit-learn built-in dataset (1990 ABD Nufus Sayimi)',
            ...datasetInfo,
            feature_descriptions: {
                MedInc: 'Bolgedeki medyan gelir (10.000$ biriminde)',
                HouseAge: 'Evlerin medyan yasi (yil)',
                AveRooms: 'Hane basina ortalama oda sayisi',
                AveBedrms: 'Hane basina ortalama yatak odasi sayisi',
                Population: 'Bolge nufusu',
                AveOccup: 'Hane basina ortalama kisi sayisi',
                Latitude: 'Enlem (kuzey-guney konumu)',
                Longitude: 'Boylam (dogu-bati konumu)',
                BedroomRatio: 'Yatak odasi orani (AveBedrms / AveRooms)',
                RoomsPerPerson: 'Kisi basina oda sayisi (AveRooms / AveOccup)',
                PopulationLog: 'Nufusun logaritmasi (buyuk degerleri normallestirir)',
                DistToSF: 'San Francisco\'ya uzaklik (derece cinsinden)'
            },
            target: {
                name: 'MedHouseVal',
                description: 'Medyan ev degeri (100.000$ biriminde)',
                range: '0.15 - 5.00 (yani $15,000 - $500,000)'
            }
        });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

/**
 * GET /api/data/models
 * Tüm eğitilmiş modellerin performans sonuçlarını döner
 */
router.get('/models', (req, res) => {
    try {
        const pythonMetrics = mlService.getPythonModelMetrics();
        const wekaMetrics = mlService.getWekaModelMetrics();
        
        res.json({
            python: pythonMetrics,
            weka: wekaMetrics
        });
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

/**
 * GET /api/data/models/compare
 * Python ve Java modellerini karşılaştırır
 */
router.get('/models/compare', (req, res) => {
    try {
        const comparison = mlService.compareModels();
        res.json(comparison);
    } catch (error) {
        res.status(500).json({ error: error.message });
    }
});

/**
 * GET /api/data/features
 * Tahmin formunda kullanılacak özellik bilgilerini döner
 */
router.get('/features', (req, res) => {
    res.json({
        features: [
            {
                name: 'MedInc',
                label: 'Medyan Gelir',
                description: 'Bolge medyan geliri (10.000$ biriminde)',
                type: 'number',
                min: 0.5, max: 15, step: 0.1, default: 3.5,
                unit: 'x $10,000',
                example: '3.5 = $35,000 yillik gelir'
            },
            {
                name: 'HouseAge',
                label: 'Ev Yasi',
                description: 'Evlerin medyan yasi',
                type: 'number',
                min: 1, max: 52, step: 1, default: 25,
                unit: 'yil',
                example: '25 = 25 yillik ev'
            },
            {
                name: 'AveRooms',
                label: 'Ortalama Oda Sayisi',
                description: 'Hane basina ortalama oda sayisi',
                type: 'number',
                min: 1, max: 15, step: 0.1, default: 5.2,
                unit: 'oda',
                example: '5.2 = ortalama 5 oda'
            },
            {
                name: 'AveBedrms',
                label: 'Ortalama Yatak Odasi',
                description: 'Hane basina ortalama yatak odasi',
                type: 'number',
                min: 0.3, max: 5, step: 0.1, default: 1.1,
                unit: 'oda',
                example: '1.1 = ortalama 1 yatak odasi'
            },
            {
                name: 'Population',
                label: 'Nufus',
                description: 'Bolge toplam nufusu',
                type: 'number',
                min: 3, max: 35000, step: 10, default: 1200,
                unit: 'kisi',
                example: '1200 kisi'
            },
            {
                name: 'AveOccup',
                label: 'Hane Buyuklugu',
                description: 'Hane basina ortalama kisi sayisi',
                type: 'number',
                min: 1, max: 10, step: 0.1, default: 3.0,
                unit: 'kisi/hane',
                example: '3.0 = ailelerin ortalama buyuklugu'
            },
            {
                name: 'Latitude',
                label: 'Enlem',
                description: 'Kuzey-guney konumu',
                type: 'number',
                min: 32.5, max: 42, step: 0.01, default: 37.5,
                unit: 'derece',
                example: '37.5 = Orta Kaliforniya'
            },
            {
                name: 'Longitude',
                label: 'Boylam',
                description: 'Dogu-bati konumu',
                type: 'number',
                min: -124.5, max: -114, step: 0.01, default: -122.2,
                unit: 'derece',
                example: '-122.2 = San Francisco civari'
            }
        ]
    });
});

module.exports = router;
