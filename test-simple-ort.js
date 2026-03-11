#!/usr/bin/env node
/**
 * 最简单的 onnxruntime 测试
 */

import ort from 'onnxruntime-node';

console.log('🧪 最简单测试\n');

// 尝试不同的 API
console.log('ort:', typeof ort);
console.log('ort.InferenceSession:', typeof ort.InferenceSession);

// 创建一个简单的会话选项
const options = {
  executionProviders: ['CPUExecutionProvider'],
};

console.log('\n尝试创建会话（不带模型，只测试 backend）...');

// 检查可用的 providers
try {
  if (ort.env && ort.env.globalInferenceSession) {
    console.log('✅ ort.env 可用');
  }
} catch (e) {
  console.log('❌ ort.env 错误:', e.message);
}

// 尝试列出所有可用的 execution providers
console.log('\n尝试获取可用 providers...');
try {
  // 不同的 API 尝试
  if (ort.getAvailableProviders) {
    console.log('可用 providers:', ort.getAvailableProviders());
  } else {
    console.log('⚠️  getAvailableProviders 不可用');
  }
} catch (e) {
  console.log('❌ 错误:', e.message);
}

console.log('\n✅ 测试完成\n');
