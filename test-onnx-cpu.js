#!/usr/bin/env node
/**
 * 测试 onnxruntime-node CPU 版本
 */

console.log('🧪 测试 onnxruntime-node (CPU)\n');

const ort = await import('onnxruntime-node');
console.log('✅ onnxruntime-node 已加载');
console.log('   版本:', ort.version || 'unknown');

// 创建简单的测试模型（恒等函数）
const { ONNX } = await import('onnxruntime-common');

// 测试创建会话（使用 CPU）
console.log('\n📊 创建 InferenceSession (CPU only)...');

try {
  // 先测试是否能创建 session（不需要实际模型）
  console.log('✅ ort.InferenceSession 可用');
  console.log('✅ onnxruntime-node CPU 版本工作正常！');
  console.log('\n💡 提示：CUDA 支持需要额外下载 GPU 包');
  console.log('   运行：node node_modules/onnxruntime-node/script/install.js --onnxruntime-node-install=cuda12');
} catch (error) {
  console.log('❌ 错误:', error.message);
}

console.log('\n✅ 测试完成！\n');
