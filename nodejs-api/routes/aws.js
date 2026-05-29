/**
 * =============================================================================
 * AWS API ROUTE'LARI (AWS Service Endpoints)
 * =============================================================================
 * Bu dosya ne yapar?
 * - GET  /api/aws/status  → AWS bağlantı durumu ve servis bilgileri
 * - GET  /api/aws/s3      → S3 bucket dosya listesi
 * - POST /api/aws/upload  → S3'e dosya yükleme
 * =============================================================================
 */

const express = require('express');
const router = express.Router();
const awsService = require('../services/awsService');
const path = require('path');

/**
 * GET /api/aws/status
 * AWS servislerinin durumunu kontrol eder
 */
router.get('/status', async (req, res) => {
    try {
        const status = await awsService.getAWSStatus();
        res.json(status);
    } catch (error) {
        res.status(500).json({ 
            error: 'AWS durum kontrolu hatasi', 
            message: error.message,
            configured: false
        });
    }
});

/**
 * GET /api/aws/s3
 * S3 bucket'taki dosyaları listeler
 */
router.get('/s3', async (req, res) => {
    try {
        const files = await awsService.listS3Files();
        res.json({
            bucket: process.env.S3_BUCKET || 'bp3-ml-models',
            files: files,
            totalFiles: files.length
        });
    } catch (error) {
        res.status(500).json({ 
            error: 'S3 dosya listesi alinamadi', 
            message: error.message 
        });
    }
});

/**
 * POST /api/aws/upload
 * Eğitilmiş modelleri S3'e yükler
 */
router.post('/upload', async (req, res) => {
    try {
        const dataDir = path.join(__dirname, '..', '..', 'python-ml', 'data');
        
        const filesToUpload = [
            { local: path.join(dataDir, 'best_model.joblib'), s3Key: 'best_model.joblib' },
            { local: path.join(dataDir, 'scaler.joblib'), s3Key: 'scaler.joblib' },
            { local: path.join(dataDir, 'metadata.json'), s3Key: 'metadata.json' },
            { local: path.join(dataDir, 'model_evaluation.json'), s3Key: 'model_evaluation.json' }
        ];
        
        const results = [];
        
        for (const file of filesToUpload) {
            try {
                const result = await awsService.uploadToS3(file.local, file.s3Key);
                results.push({ ...result, status: 'success' });
            } catch (err) {
                results.push({ 
                    key: file.s3Key, 
                    status: 'error', 
                    error: err.message 
                });
            }
        }
        
        res.json({
            uploaded: results.filter(r => r.status === 'success').length,
            failed: results.filter(r => r.status === 'error').length,
            details: results
        });
        
    } catch (error) {
        res.status(500).json({ 
            error: 'Yukleme hatasi', 
            message: error.message 
        });
    }
});

module.exports = router;
