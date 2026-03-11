/**
 * 深度调试 onnxruntime-node backend 注册 (CJS 版本)
 */

const ort = require('onnxruntime-node');
const ortCommon = require('onnxruntime-common');
const path = require('path');
const fs = require('fs');

console.log('🔬 深度调试 backend 注册\n');

// 1. 检查支持的 backend
console.log('1️⃣ listSupportedBackends():');
const backends = ort.listSupportedBackends();
backends.forEach(b => {
    console.log(`   - ${b.name}: bundled=${b.bundled}`);
});
console.log('');

// 2. 检查已注册的 backend
console.log('2️⃣ env.backends:');
console.log('   ', ortCommon.env.backends);
console.log('');

// 3. 尝试获取 backend
console.log('3️⃣ 尝试获取 backend:');
try {
    const cudaBackend = ortCommon.getBackend('cuda');
    console.log('   ✅ CUDA backend:', cudaBackend ? 'found' : 'not found');
} catch (e) {
    console.log('   ❌ CUDA backend:', e.message);
}

try {
    const cpuBackend = ortCommon.getBackend('cpu');
    console.log('   ✅ CPU backend:', cpuBackend ? 'found' : 'not found');
} catch (e) {
    console.log('   ❌ CPU backend:', e.message);
}
console.log('');

// 4. 检查 binding 路径
console.log('4️⃣ Binding 路径:');
const bindingPath = require.resolve('onnxruntime-node');
console.log('   onnxruntime-node 路径:', bindingPath);
const actualBindingPath = path.join(path.dirname(bindingPath), '../bin/napi-v6/linux/x64/onnxruntime_binding.node');
console.log('   Binding 实际路径:', actualBindingPath);
console.log('   Binding 存在:', fs.existsSync(actualBindingPath));
console.log('');

// 5. 检查 CUDA provider
const cudaProviderPath = path.join(path.dirname(bindingPath), '../bin/napi-v6/linux/x64/runtimes/linux-x64/native/libonnxruntime_providers_cuda.so');
console.log('5️⃣ CUDA provider:');
console.log('   路径:', cudaProviderPath);
console.log('   存在:', fs.existsSync(cudaProviderPath));
console.log('');

// 6. 检查 backend.js 中的注册
console.log('6️⃣ Backend 注册代码:');
const backendJsPath = path.join(path.dirname(bindingPath), 'backend.js');
const backendJs = fs.readFileSync(backendJsPath, 'utf-8');
const registerMatch = backendJs.match(/registerBackend\([^)]+\)/g);
console.log('   注册调用:', registerMatch);
