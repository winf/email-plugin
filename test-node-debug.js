/**
 * 调试 onnxruntime-node backend 注册
 */

import ort from 'onnxruntime-node';
import { listSupportedBackends } from 'onnxruntime-node';

console.log('🔍 调试 onnxruntime-node backend\n');

// 检查可用后端
console.log('📊 listSupportedBackends():');
const backends = listSupportedBackends();
backends.forEach(b => {
    console.log(`   - ${b.name}: bundled=${b.bundled}`);
});
console.log('');

// 检查 ort 对象
console.log('📦 ort 对象:');
console.log('   env:', ort.env);
console.log('   wasm:', ort.env?.wasm);
console.log('');

// 检查模块路径
import { createRequire } from 'module';
const require = createRequire(import.meta.url);
const path = require('path');

try {
    const nodePath = require.resolve('onnxruntime-node');
    console.log('📍 onnxruntime-node 路径:', nodePath);
    
    const bindingPath = path.join(path.dirname(nodePath), 'bin', 'napi-v6', 'linux', 'x64', 'onnxruntime_binding.node');
    console.log('📍 Binding 路径:', bindingPath);
    
    const fs = require('fs');
    if (fs.existsSync(bindingPath)) {
        console.log('✅ Binding 文件存在');
    } else {
        console.log('❌ Binding 文件不存在');
    }
} catch (e) {
    console.log('❌ 错误:', e.message);
}
