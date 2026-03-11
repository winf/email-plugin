#!/usr/bin/env node
/**
 * 调试 backend 注册
 */

import * as ort from 'onnxruntime-node';
import { getBackend } from 'onnxruntime-common';

console.log('🔍 调试 backend 注册\n');

// 检查 ort 导出
console.log('ort 导出:', Object.keys(ort).join(', '));

// 尝试获取 backend
try {
  const cpuBackend = getBackend('cpu');
  console.log('✅ CPU backend:', cpuBackend ? '已注册' : '未注册');
} catch (e) {
  console.log('❌ CPU backend 错误:', e.message);
}

try {
  const cudaBackend = getBackend('cuda');
  console.log('✅ CUDA backend:', cudaBackend ? '已注册' : '未注册');
} catch (e) {
  console.log('❌ CUDA backend 错误:', e.message);
}

// 检查 binding
import binding from 'onnxruntime-node/dist/binding.js';
console.log('\n📊 binding:', typeof binding);
console.log('   binding.initOrt:', typeof binding.initOrt);
console.log('   binding.binding:', typeof binding.binding);

console.log('\n✅ 完成\n');
