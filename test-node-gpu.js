/**
 * 测试 onnxruntime-node GPU 支持
 */

import ort from 'onnxruntime-node';

async function test() {
    console.log('🧪 onnxruntime-node GPU 测试\n');
    
    // 检查后端
    console.log('📊 可用后端:', ort.env.wasm ? 'wasm' : 'native');
    console.log('📦 版本:', ort.env.version);
    console.log('');
    
    // 设置环境变量
    process.env.ORT_PROVIDER = 'cuda';
    process.env.ORT_TENSORRT_ENGINE_CACHE_ENABLE = '1';
    
    console.log('🔧 环境变量:');
    console.log('   ORT_PROVIDER:', process.env.ORT_PROVIDER);
    console.log('   LD_LIBRARY_PATH:', process.env.LD_LIBRARY_PATH ? '已设置' : '未设置');
    console.log('');
    
    const MODEL_PATH = '/home/xiexun/models/embedding/bge-small-zh-v1.5-onnx/onnx/model_quantized.onnx';
    
    try {
        console.log('🎮 创建 GPU 会话...');
        const session = await ort.InferenceSession.create(MODEL_PATH, {
            executionProviders: ['CUDAExecutionProvider', 'CPUExecutionProvider'],
            graphOptimizationLevel: 'all',
        });
        
        console.log('✅ GPU 会话创建成功！\n');
        
        // 测试推理
        const inputIds = new Int64Array([101, 200, 201, 202, 102, 0, 0, 0]);
        const attentionMask = new Int64Array([1, 1, 1, 1, 1, 0, 0, 0]);
        const tokenTypeIds = new Int64Array([0, 0, 0, 0, 0, 0, 0, 0]);
        
        const feeds = {
            input_ids: new ort.Tensor('int64', inputIds, [1, 8]),
            attention_mask: new ort.Tensor('int64', attentionMask, [1, 8]),
            token_type_ids: new ort.Tensor('int64', tokenTypeIds, [1, 8]),
        };
        
        console.log('🚀 开始推理...');
        const start = Date.now();
        const results = await session.run(feeds);
        const time = Date.now() - start;
        
        console.log(`⏱️  推理时间：${time}ms`);
        console.log(`📊 输出形状：${results.sentence_embedding.dims}`);
        console.log('\n🎉 测试成功！\n');
        
    } catch (error) {
        console.error('❌ 错误:', error.message);
        console.error('');
        console.error('详细错误:', error);
    }
}

test();
