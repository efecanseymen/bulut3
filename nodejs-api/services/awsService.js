/**
 * =============================================================================
 * AWS SERVİS MODÜLÜ (AWS Service)
 * =============================================================================
 * Bu dosya ne yapar?
 * - AWS S3 ve Lambda servisleriyle iletişim kurar
 * - S3'e dosya yükler / indirir
 * - Lambda fonksiyonunu çağırır (invoke)
 * - AWS bağlantı durumunu kontrol eder
 * 
 * AWS SDK v3 kullanıyoruz:
 * - Modüler yapı: Sadece ihtiyacımız olan servisleri yüklüyoruz (S3, Lambda)
 * - v2'ye göre daha hafif ve hızlı
 * =============================================================================
 */

const { S3Client, ListObjectsV2Command, GetObjectCommand, PutObjectCommand, HeadBucketCommand } = require('@aws-sdk/client-s3');
const { LambdaClient, InvokeCommand, GetFunctionCommand } = require('@aws-sdk/client-lambda');
const fs = require('fs');
const path = require('path');

// AWS istemcileri oluştur
const getS3Client = () => {
    return new S3Client({
        region: process.env.AWS_REGION || 'eu-central-1',
        credentials: {
            accessKeyId: process.env.AWS_ACCESS_KEY_ID,
            secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY
        }
    });
};

const getLambdaClient = () => {
    return new LambdaClient({
        region: process.env.AWS_REGION || 'eu-central-1',
        credentials: {
            accessKeyId: process.env.AWS_ACCESS_KEY_ID,
            secretAccessKey: process.env.AWS_SECRET_ACCESS_KEY
        }
    });
};

/**
 * S3 bucket'ın erişilebilir olup olmadığını kontrol eder
 */
async function checkS3Connection() {
    try {
        const s3 = getS3Client();
        const bucket = process.env.S3_BUCKET || 'bp3-ml-models';
        
        await s3.send(new HeadBucketCommand({ Bucket: bucket }));
        return { connected: true, bucket: bucket };
    } catch (error) {
        return { connected: false, error: error.message };
    }
}

/**
 * S3 bucket'taki dosyaları listeler
 */
async function listS3Files() {
    const s3 = getS3Client();
    const bucket = process.env.S3_BUCKET || 'bp3-ml-models';
    
    const command = new ListObjectsV2Command({
        Bucket: bucket
    });
    
    const response = await s3.send(command);
    
    return (response.Contents || []).map(item => ({
        key: item.Key,
        size: item.Size,
        lastModified: item.LastModified,
        sizeFormatted: formatBytes(item.Size)
    }));
}

/**
 * S3'e dosya yükler
 */
async function uploadToS3(filePath, s3Key) {
    const s3 = getS3Client();
    const bucket = process.env.S3_BUCKET || 'bp3-ml-models';
    
    const fileContent = fs.readFileSync(filePath);
    
    const command = new PutObjectCommand({
        Bucket: bucket,
        Key: s3Key,
        Body: fileContent
    });
    
    await s3.send(command);
    
    return {
        bucket: bucket,
        key: s3Key,
        size: fileContent.length,
        url: `s3://${bucket}/${s3Key}`
    };
}

/**
 * Lambda fonksiyonunu çağırır (tahmin için)
 * Önce API Gateway HTTP endpoint'ini dener (daha hızlı),
 * başarısız olursa AWS SDK ile doğrudan invoke eder.
 */
async function invokeLambda(payload) {
    // Önce API Gateway URL üzerinden dene
    const apiUrl = process.env.LAMBDA_API_URL;
    if (apiUrl) {
        try {
            console.log('Lambda API Gateway ile cagiriliyor...');
            const response = await fetch(apiUrl, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            
            const data = await response.json();
            
            // API Gateway Lambda proxy yanıtını parse et
            if (data.statusCode && data.body) {
                const body = typeof data.body === 'string' ? JSON.parse(data.body) : data.body;
                return { statusCode: data.statusCode, functionError: null, result: body };
            }
            
            // Doğrudan yanıt
            return { statusCode: 200, functionError: null, result: data };
        } catch (httpError) {
            console.log('API Gateway hatasi, SDK ile deneniyor:', httpError.message);
        }
    }
    
    // Fallback: AWS SDK ile doğrudan invoke
    const lambda = getLambdaClient();
    const functionName = process.env.LAMBDA_FUNCTION_NAME || 'bp3-predict';
    
    const command = new InvokeCommand({
        FunctionName: functionName,
        InvocationType: 'RequestResponse',
        Payload: JSON.stringify({
            body: JSON.stringify(payload)
        })
    });
    
    const response = await lambda.send(command);
    const responsePayload = JSON.parse(new TextDecoder().decode(response.Payload));
    
    return {
        statusCode: response.StatusCode,
        functionError: response.FunctionError || null,
        result: typeof responsePayload.body === 'string' 
            ? JSON.parse(responsePayload.body) 
            : responsePayload
    };
}

/**
 * Lambda fonksiyonunun durumunu kontrol eder
 */
async function checkLambdaStatus() {
    try {
        const lambda = getLambdaClient();
        const functionName = process.env.LAMBDA_FUNCTION_NAME || 'bp3-predict';
        
        const command = new GetFunctionCommand({
            FunctionName: functionName
        });
        
        const response = await lambda.send(command);
        
        return {
            exists: true,
            name: functionName,
            runtime: response.Configuration.Runtime,
            state: response.Configuration.State,
            lastModified: response.Configuration.LastModified,
            memorySize: response.Configuration.MemorySize,
            timeout: response.Configuration.Timeout
        };
    } catch (error) {
        return {
            exists: false,
            name: process.env.LAMBDA_FUNCTION_NAME || 'bp3-predict',
            error: error.message
        };
    }
}

/**
 * Lokal tahmin (Lambda olmadan, doğrudan Python modeli ile)
 * Bu fonksiyon Lambda kurulmadan önce veya yedek olarak kullanılır
 */
async function localPredict(features) {
    const { spawn } = require('child_process');
    
    return new Promise((resolve, reject) => {
        const pythonScript = path.join(__dirname, '..', '..', 'python-ml', 'predict_single.py');
        const inputJson = JSON.stringify(features);
        
        const python = spawn('python', [pythonScript, inputJson], {
            env: { ...process.env, PYTHONIOENCODING: 'utf-8' }
        });
        
        let output = '';
        let errorOutput = '';
        
        python.stdout.on('data', (data) => {
            output += data.toString();
        });
        
        python.stderr.on('data', (data) => {
            errorOutput += data.toString();
        });
        
        python.on('close', (code) => {
            if (code === 0) {
                try {
                    resolve(JSON.parse(output));
                } catch (e) {
                    reject(new Error(`Python cikti parse hatasi: ${output}`));
                }
            } else {
                reject(new Error(`Python hata (code ${code}): ${errorOutput}`));
            }
        });
    });
}

/**
 * AWS genel durum raporu
 */
async function getAWSStatus() {
    const s3Status = await checkS3Connection();
    const lambdaStatus = await checkLambdaStatus();
    
    let s3Files = [];
    if (s3Status.connected) {
        try {
            s3Files = await listS3Files();
        } catch (e) {
            // S3 dosya listesi alınamazsa sessizce devam et
        }
    }
    
    return {
        region: process.env.AWS_REGION || 'yapilandirilmadi',
        s3: {
            ...s3Status,
            files: s3Files
        },
        lambda: lambdaStatus,
        configured: !!(process.env.AWS_ACCESS_KEY_ID && process.env.AWS_SECRET_ACCESS_KEY)
    };
}

// Yardımcı: Byte formatla
function formatBytes(bytes) {
    if (bytes === 0) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

module.exports = {
    checkS3Connection,
    listS3Files,
    uploadToS3,
    invokeLambda,
    checkLambdaStatus,
    localPredict,
    getAWSStatus
};
