/**
 * GPU 嵌入服务 - 使用 Python 后端
 * 因为 onnxruntime-node 的预编译 binding 不支持 CUDA
 */

import { spawn } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PYTHON_SCRIPT = path.join(__dirname, '..', '..', 'scripts', 'embedding-service.py');

/**
 * 使用 Python 后端获取嵌入向量
 * @param {string} text - 输入文本
 * @returns {Promise<number[]>} - 512 维嵌入向量
 */
export async function getEmbedding(text) {
    return new Promise((resolve, reject) => {
        const python = spawn('python3', [PYTHON_SCRIPT, text]);
        
        let output = '';
        let error = '';
        
        python.stdout.on('data', (data) => {
            output += data.toString();
        });
        
        python.stderr.on('data', (data) => {
            error += data.toString();
        });
        
        python.on('close', (code) => {
            if (code !== 0) {
                reject(new Error(`Python 进程退出码 ${code}: ${error}`));
                return;
            }
            
            try {
                const result = JSON.parse(output);
                if (result.success) {
                    resolve(result.embedding);
                } else {
                    reject(new Error(result.error || 'Unknown error'));
                }
            } catch (e) {
                reject(new Error(`JSON 解析失败：${e.message}\n输出：${output}`));
            }
        });
        
        python.on('error', (err) => {
            reject(new Error(`Python 进程启动失败：${err.message}`));
        });
    });
}

/**
 * 批量获取嵌入向量
 * @param {string[]} texts - 输入文本数组
 * @returns {Promise<number[][]>} - 嵌入向量数组
 */
export async function getEmbeddings(texts) {
    const results = [];
    for (const text of texts) {
        results.push(await getEmbedding(text));
    }
    return results;
}

// 测试
if (import.meta.url === `file://${process.argv[1]}`) {
    (async () => {
        console.log('🧪 测试 Python 嵌入服务\n');
        
        const texts = ['你好，世界', 'GPU 加速', 'OpenClaw 邮箱插件'];
        
        for (const text of texts) {
            try {
                const embedding = await getEmbedding(text);
                console.log(`✅ "${text}": ${embedding.length} 维`);
            } catch (e) {
                console.log(`❌ "${text}": ${e.message}`);
            }
        }
    })();
}
