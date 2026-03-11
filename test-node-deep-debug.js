/**
 * 深度调试 onnxruntime-node backend 注册
 */

import ort from 'onnxruntime-node';
import { listSupportedBackends } from 'onnxruntime-node';
import ortCommon from 'onnxruntime-common';
const { env, getBackend } = ortCommon;

console.log('🔬 深度调试 backend 注册\n');

// 1. 检查支持的 backend
console.log('1️⃣ listSupportedBackends():');
const backends = listSupportedBackends();
backends.forEach(b => {
    console.log(`   - ${b.name}: bundled=${b.bundled}`);
});
console.log('');

// 2. 检查已注册的 backend
console.log('2️⃣ env.backends:');
console.log('   ', env.backends);
console.log('');

// 3. 尝试获取 backend
console.log('3️⃣ 尝试获取 backend:');
try {
    const cudaBackend = getBackend('cuda');
    console.log('   ✅ CUDA backend:', cudaBackend);
} catch (e) {
    console.log('   ❌ CUDA backend:', e.message);
}

try {
    const cpuBackend = getBackend('cpu');
    console.log('   ✅ CPU backend:', cpuBackend ? 'found' : 'not found');
} catch (e) {
    console.log('   ❌ CPU backend:', e.message);
}
console.log('');

// 4. 检查 binding
console.log('4️⃣ 检查 binding:');
import { createRequire } from 'module';
const require = createRequire(import.meta.url);
const bindingPath = require.resolve('onnxruntime-node');
console.log('   onnxruntime-node 路径:', bindingPath);

const path = require('path');
const fs = require('fs');
const actualBindingPath = path.join(path.dirname(bindingPath), '../bin/napi-v6/linux/x64/onnxruntime_binding.node');
console.log('   Binding 实际路径:', actualBindingPath);
console.log('   Binding 存在:', fs.existsSync(actualBindingPath));
console.log('');

// 5. 检查 CUDA provider
const cudaProviderPath = path.join(path.dirname(bindingPath), '../bin/napi-v6/linux/x64/runtimes/linux-x64/native/libonnxruntime_providers_cuda.so');
console.log('5️⃣ CUDA provider:');
console.log('   路径:', cudaProviderPath);
console.log('   存在:', fs.existsSync(cudaProviderPath));
