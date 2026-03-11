/**
 * 直接测试 onnxruntime binding
 */

const path = require('path');

console.log('🔬 直接测试 binding\n');

// 加载 binding
const bindingPath = path.join(__dirname, 'node_modules/onnxruntime-node/bin/napi-v6/linux/x64/onnxruntime_binding.node');
console.log('📍 Binding 路径:', bindingPath);

const binding = require(bindingPath);
console.log('✅ Binding 加载成功\n');

// 检查 binding 对象
console.log('📊 Binding 对象:');
console.log('   类型:', typeof binding);
console.log('   键:', Object.keys(binding));
console.log('');

// 检查 listSupportedBackends
if (binding.listSupportedBackends) {
    console.log('📋 listSupportedBackends():');
    const backends = binding.listSupportedBackends();
    backends.forEach(b => {
        console.log(`   - ${b.name}: bundled=${b.bundled}`);
    });
    console.log('');
}

// 检查 InferenceSession
if (binding.InferenceSession) {
    console.log('✅ InferenceSession 存在');
    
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
        
        // 测试推理
        const inputIds = BigInt64Array.from([101n, 200n, 201n, 202n, 102n, 0n, 0n, 0n]);
        const feeds = {
            input_ids: { type: 'int64', data: inputIds, dims: [1, 8] },
        };
        
        console.log('🚀 推理...');
        const result = session.run(feeds, ['sentence_embedding']);
        console.log('✅ 推理成功！');
        console.log('   输出形状:', result.sentence_embedding.dims);
        
    } catch (e) {
        console.log('❌ 错误:', e.message);
        console.log('');
        console.log('详细:', e);
    }
} else {
    console.log('❌ InferenceSession 不存在');
}
