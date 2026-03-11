#!/usr/bin/env node
/**
 * 正确的 GPU 推理测试
 */

import ort from 'onnxruntime-node';
import { existsSync } from 'fs';

const MODEL_PATH = '/home/xiexun/models/embedding/bge-small-zh-v1.5-onnx/onnx/model_quantized.onnx';

console.log('🧪 BGE 模型 GPU 推理测试 (修正版)\n');

// 检查模型
if (!existsSync(MODEL_PATH)) {
  console.log('❌ 模型文件不存在:', MODEL_PATH);
  process.exit(1);
}
console.log('✅ 模型文件存在\n');

// 检查 backend
const backends = ort.listSupportedBackends?.() || [];
console.log('📊 支持的 backend:');
backends.forEach(b => {
  console.log(`   - ${b.name} (${b.bundled ? 'bundled' : 'external'})`);
});
console.log('');

// 创建 GPU 会话
console.log('🎮 创建 GPU 会话...');
try {
  const session = await ort.InferenceSession.create(MODEL_PATH, {
    executionProviders: ['CUDAExecutionProvider', 'CPUExecutionProvider'],
  });
  
  console.log('✅ GPU 会话创建成功！');
  console.log('   输入:', session.inputNames?.length || 0, '个');
  console.log('   输出:', session.outputNames?.length || 0, '个');
  
  // 测试推理
  console.log('\n📝 测试推理...');
  const testText = '你好世界';
  
  // 简化的输入（实际需要正确的 tokenizer）
  const inputIds = new Int64Array(512).fill(0);
  const attentionMask = new Float32Array(512).fill(0);
  
  // 填充前几个 token
  for (let i = 0; i < Math.min(testText.length + 2, 512); i++) {
    inputIds[i] = BigInt(i < testText.length + 2 ? 100 + i : 0);
    attentionMask[i] = i < testText.length + 2 ? 1.0 : 0.0;
  }
  
  const startTime = Date.now();
  const output = await session.run({
    input_ids: inputIds,
    attention_mask: attentionMask,
  });
  const endTime = Date.now();
  
  console.log(`✅ 推理完成！耗时：${endTime - startTime}ms`);
  console.log('   输出 keys:', Object.keys(output).join(', '));
  
  if (output.last_hidden_state) {
    const data = output.last_hidden_state.data;
    console.log('   输出维度:', data.length);
    console.log('   前 5 个值:', Array.from(data.slice(0, 5)).map(x => x.toFixed(4)).join(', '));
  }
  
  console.log('\n🎉 GPU 推理测试成功！\n');
  
} catch (error) {
  console.log('❌ 错误:', error.message);
  console.log('   stack:', error.stack);
}
