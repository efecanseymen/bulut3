/**
 * =============================================================================
 * TAHMİN API ROUTE'LARI (Prediction Endpoints)
 * =============================================================================
 * Bu dosya ne yapar?
 * - POST /api/predict         → Ev fiyat tahmini yapar
 * - POST /api/predict/lambda  → AWS Lambda üzerinden tahmin yapar
 * - POST /api/predict/local   → Lokal Python modeli ile tahmin yapar
 * 
 * Her iki yol da aynı sonucu verir. Fark:
 * - Lambda: Bulutta çalışır (serverless, ölçeklenebilir)
 * - Local: Kendi bilgisayarında çalışır (hızlı, AWS gerektirmez)
 * =============================================================================
 */

const express = require('express');
const router = express.Router();
const awsService = require('../services/awsService');
const mlService = require('../services/mlService');

/**
 * POST /api/predict
 * Ana tahmin endpoint'i - Önce Lambda dener, başarısız olursa lokal kullanır
 * 
 * Body:
 * {
 *   "MedInc": 3.5,        // Medyan gelir (10.000$ cinsinden)
 *   "HouseAge": 25,       // Ev yaşı (yıl)
 *   "AveRooms": 5.2,      // Ortalama oda sayısı
 *   "AveBedrms": 1.1,     // Ortalama yatak odası sayısı
 *   "Population": 1200,   // Nüfus
 *   "AveOccup": 3.0,      // Ortalama hane büyüklüğü
 *   "Latitude": 37.5,     // Enlem
 *   "Longitude": -122.2   // Boylam
 * }
 */
router.post('/', async (req, res) => {
    try {
        const features = req.body;
        
        // Zorunlu alan kontrolü
        const required = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                         'Population', 'AveOccup', 'Latitude', 'Longitude'];
        const missing = required.filter(f => features[f] === undefined || features[f] === null);
        
        if (missing.length > 0) {
            return res.status(400).json({
                error: `Eksik ozellikler: ${missing.join(', ')}`,
                required: required,
                received: Object.keys(features)
            });
        }
        
        let result;
        let source = 'unknown';
        
        // Önce Lambda'yı dene
        if (process.env.AWS_ACCESS_KEY_ID && process.env.LAMBDA_FUNCTION_NAME) {
            try {
                console.log('Lambda ile tahmin deneniyor...');
                const lambdaResult = await awsService.invokeLambda(features);
                result = lambdaResult.result;
                source = 'aws-lambda';
                console.log('Lambda tahmin basarili!');
            } catch (lambdaError) {
                console.log('Lambda hatasi, lokal modele geciyor:', lambdaError.message);
            }
        }
        
        // Lambda başarısızsa lokal Python modeli kullan
        if (!result) {
            try {
                console.log('Lokal Python modeli ile tahmin yapiliyor...');
                result = await mlService.predictLocal(features);
                source = 'local-python';
                console.log('Lokal tahmin basarili!');
            } catch (localError) {
                return res.status(500).json({
                    error: 'Tahmin yapilamadi',
                    lambda_error: 'Lambda yapilandirilmamis veya hata',
                    local_error: localError.message
                });
            }
        }
        
        res.json({
            ...result,
            source: source,
            timestamp: new Date().toISOString()
        });
        
    } catch (error) {
        console.error('Tahmin hatasi:', error);
        res.status(500).json({ error: error.message });
    }
});

/**
 * POST /api/predict/lambda
 * Sadece Lambda üzerinden tahmin yapar
 */
router.post('/lambda', async (req, res) => {
    try {
        const result = await awsService.invokeLambda(req.body);
        res.json({
            ...result,
            source: 'aws-lambda',
            timestamp: new Date().toISOString()
        });
    } catch (error) {
        res.status(500).json({ 
            error: 'Lambda tahmin hatasi', 
            message: error.message 
        });
    }
});

/**
 * POST /api/predict/local
 * Sadece lokal Python modeli ile tahmin yapar
 */
router.post('/local', async (req, res) => {
    try {
        const result = await mlService.predictLocal(req.body);
        res.json({
            ...result,
            source: 'local-python',
            timestamp: new Date().toISOString()
        });
    } catch (error) {
        res.status(500).json({ 
            error: 'Lokal tahmin hatasi', 
            message: error.message 
        });
    }
});

module.exports = router;
