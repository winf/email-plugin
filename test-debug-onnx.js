#!/usr/bin/env node
/**
 * 调试 onnxruntime-node backend 问题
 */

import ort from 'onnxruntime-node';

console.log('🔍 调试 onnxruntime-node\n');

console.log('📊 onnxruntime-node 信息:');
console.log('   版本:', ort.version || 'unknown');
console.log('   可用执行提供者:', ort.getAvailableProviders ? ort.getAvailableProviders() : 'API 不可用');

console.log('\n📊 Env 信息:');
console.log('   Env:', ort.Env ? '存在' : '不存在');

console.log('\n📊 尝试列出所有 providers...');
try {
  // 尝试不同的 API
  if (ort.session) {
    console.log('   ort.session 存在');
  }
  if (ort.InferenceSession) {
    console.log('   ort.InferenceSession 存在');
  }
} catch (e) {
  console.log('   错误:', e.message);
}

console.log('\n📊 检查二进制文件...');
import { existsSync, readdirSync } from 'fs';
import path from 'path';

const binPath = '/home/xiexun/Documents/openclaw-plugin-gen/node_modules/onnxruntime-node/bin/napi-v6/linux/x64';
if (existsSync(binPath)) {
  const files = readdirSync(binPath);
  console.log('   目录:', binPath);
  console.log('   文件:', files.join(', '));
  
  // 检查 .node 文件
  const nodeFiles = files.filter(f => f.endsWith('.node'));
  console.log('   .node 文件:', nodeFiles.join(', '));
}

console.log('\n✅ 调试完成\n');
