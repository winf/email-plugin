/**
 * 测试手动初始化 ORT
 */

const path = require('path');

console.log('🔬 测试手动初始化 ORT\n');

// 加载 binding
const bindingPath = path.join(__dirname, 'node_modules/onnxruntime-node/bin/napi-v6/linux/x64/onnxruntime_binding.node');
const binding = require(bindingPath);

console.log('✅ Binding 加载成功\n');

// 手动初始化
console.log('🔧 手动初始化 ORT...');
try {
    binding.initOrtOnce(2, null);  // logLevel=2 (warning), Tensor 构造函数
    console.log('✅ ORT 初始化成功\n');
} catch (e) {
    console.log('❌ ORT 初始化失败:', e.message);
    console.log('');
}

// 检查 listSupportedBackends
console.log('📋 listSupportedBackends():');
const backends = binding.listSupportedBackends();
backends.forEach(b => {
    console.log(`   - ${b.name}: bundled=${b.bundled}`);
});
console.log('');

// 尝试创建会话
const MODEL_PATH = path.join(__dirname, 'models/embedding/bge-small-zh-v1.5-onnx/onnx/model_quantized.onnx');
console.log('📦 模型路径:', MODEL_PATH);

try {
    console.log('🎮 创建会话 (CUDA)...');
    const session = new binding.InferenceSession();
    session.loadModel(MODEL_PATH, {
        executionProviders: ['CUDAExecutionProvider', 'CPUExecutionProvider'],
    });
    console.log('✅ 会话创建成功！\n');
} catch (e) {
    console.log('❌ 错误:', e.message);
}
